"""Receding horizon shooting with the frozen JEPA readout and 40 ms residual."""
import numpy as np

from .embodiment import ActionCommand


def transition(net, robot, pos, velocity, moves, grip, weights):
    """Batched free/TCP-attached motion. velocity is displacement per control tick."""
    n = len(pos)
    state = np.tile(net.state_vector_from_obs(dict(robot=robot, objects={})), (n, 1))
    state[:, :3] = pos * [1.8, 2.2, 2.]
    latent = net.encode_context(state)
    inputs = np.column_stack([np.vstack([moves, np.zeros_like(moves)]), np.full(2*n, grip)])
    future, _ = net.predict_next(np.vstack([latent, latent]), inputs)
    raw = (future[:n]-future[n:]) @ net.W_probe.T
    features = np.column_stack([raw, moves, velocity])
    return raw, features, raw + features @ weights


def norm(x):
    return np.linalg.norm(x, axis=1)


def shoot(net, robot, goal, grip, weights, neighbors=(), horizon=5, belief=None, contact=None, lift_limit=None):
    """Compare feedback schedules. Re-initialize from measurements at every tick."""
    if belief is not None and horizon!=5:
        raise ValueError("Object calibration requires five steps")
    if weights is None or type(horizon) is not int or not 2 <= horizon <= 10:
        raise ValueError("Expected calibrated model and finite horizon")
    gains = np.array([.39, .65, .8775, .8775, 1., .8, .65])
    damping = np.array([0., 0., 0., .25, .15, .45, .3])
    if belief is not None:
        gains = np.append(gains,.9)
        damping = np.append(damping,.25)
    pos = np.tile(np.asarray(robot["ee_pos"],float), (len(gains),1))
    velocity = np.tile(np.asarray(robot["ee_vel"])*.04, (len(gains),1))
    carried = robot["held_object"]
    limit = .014 if carried else .017
    if lift_limit is not None:
        limit = min(limit,lift_limit)
    score = np.zeros(len(gains))
    safe = np.ones(len(gains),bool)
    path = []
    commands = []
    for t in range(horizon):
        diff = goal-pos
        moves = diff*gains[:,None]
        moves *= np.minimum(1.,limit/np.maximum(norm(moves),1e-9))[:,None]
        moves -= damping[:,None]*velocity
        moves *= np.minimum(1.,limit/np.maximum(norm(moves),1e-9))[:,None]
        if belief is not None:
            # An additional jerk-reducing option for picking up a load.
            delta = moves[-1]-velocity[-1]
            moves[-1] = velocity[-1]+delta*min(1.,.005/max(1e-9,np.linalg.norm(delta)))
            moves[-1] *= min(1.,limit/max(1e-9,np.linalg.norm(moves[-1])))
        raw, features, step = transition(net,robot,pos,velocity,moves,grip,weights)
        safe &= np.isfinite(step).all(axis=1) & (norm(step-moves)<.012)
        if t == 0:
            first = moves, raw, features, step
        pos = pos+step
        path.append(pos)
        commands.append(moves)
        # Static table objects. When grasped, allow clearance for the payload below TCP.
        for obj in neighbors:
            clearance = norm(pos[:,:2]-obj["xy"]) - obj["width"]*.5 - (.048 if carried else .038)
            low = pos[:,2] < obj["height"] + (.085 if carried else .035)
            safe &= ~(low & (clearance < 0))
            score += low * np.maximum(.02-clearance,0)*2
        score += norm(goal-pos) + .08*norm(moves) + .07*norm(step-velocity)
        velocity = step
    score += 2*norm(goal-pos) + .45*norm(velocity)
    if not safe.any():
        return None
    nominal = int(np.where(safe[:7],score[:7],np.inf).argmin())
    extra = {}
    if belief is not None:
        if hasattr(contact,"predict"):
            prediction = contact.predict(robot,np.asarray(commands))
        else:
            prediction = contact.forecast(robot,first[0]) if contact is not None else None
        risk,blocked,states,frames = belief.evaluate(robot,np.asarray(path),grip,prediction)
        safe &= ~blocked & np.isfinite(risk)
        if not safe.any():
            return None
        score += risk
        if not carried:
            safe[-1] = False
            if not safe.any():
                return None
    i = int(np.where(safe,score,np.inf).argmin())
    if belief is not None:
        if prediction is not None and len(prediction)==3:
            dz,load,loss = prediction
            extra["interaction"] = dict(relative_z=float(dz[0,i]),force=float(load[0,i]),
                separation=float(loss[i]),relative_path=dz[:,i].tolist(),forces=load[:,i].tolist())
        elif prediction is not None:
            extra["interaction"] = dict(relative_z=float(prediction[0][i]),force=float(prediction[1][i]))
        extra.update(next_state=states[i],objects=frames[:,i].round(7).tolist(),
                     risk=dict(nominal=nominal,penalty=float(risk[i]),blocked=int(blocked.sum()),
                               changed=bool(norm(first[0]-first[0][nominal])[i]>1e-6)))
    moves, raw, features, step = first
    cmd = ActionCommand(*moves[i].tolist(),gripper_cmd=grip,source="visual_mpc")
    return cmd,dict(**extra,before=np.array(robot["ee_pos"]),features=features[i],raw=raw[i],
                    predicted=step[i],choice=i,costs=[round(float(x),7) if ok else None
                    for x,ok in zip(score,safe)],changed=bool(norm(moves-moves[1])[i]>1e-6),
                    fallback=False,path=np.array(path)[:,i].round(7).tolist())


def rollout_errors(net, samples, weights, horizon=5):
    """Open-loop forecasts on recorded commands, excluding changes in contact regime."""
    windows = [samples[i:i+horizon] for i in range(0,len(samples)-horizon+1,horizon)
               if len({s["robot"]["held_object"] for s in samples[i:i+horizon]})==1]
    if not windows:
        return {}
    errors = []
    for w in windows:
        r = w[0]["robot"]
        pos = np.array([r["ee_pos"]])
        vel = np.array([r["ee_vel"]])*.04
        row = []
        for sample in w:
            cmd = sample["action"]
            _,_,vel = transition(net,r,pos,vel,np.array([cmd[:3]]),cmd[3],weights)
            pos = pos+vel
            row.append(float(np.linalg.norm(pos[0]-sample["before"]-sample["actual"])))
        errors.append(row)
    return dict(windows=len(errors),rmse_mm=(1000*np.sqrt(np.mean(np.square(errors),axis=0))).round(4).tolist())
