"""Small TF Example reader for the TACO Play TFDS export, without TensorFlow."""
from google.protobuf import descriptor_pb2,message_factory,descriptor_pool


def schema():
    file = descriptor_pb2.FileDescriptorProto(name="example.proto",syntax="proto3")
    for name,fields in {
        "BytesList":[("value",12,3)],"FloatList":[("value",2,3)],"Int64List":[("value",3,3)],
        "Feature":[("bytes_list","BytesList",1),("float_list","FloatList",1),("int64_list","Int64List",1)],
        "Entry":[("key",9,1),("value","Feature",1)],
        "Features":[("feature","Entry",3)],"Example":[("features","Features",1)]
    }.items():
        msg = file.message_type.add(name=name)
        for i,(key,kind,label) in enumerate(fields,1):
            field = msg.field.add(name=key,label=label,number=i)
            if isinstance(kind,str):
                field.type,field.type_name = 11,kind
            else:
                field.type = kind
    pool = descriptor_pool.DescriptorPool()
    pool.Add(file)
    return message_factory.GetMessageClass(pool.FindMessageTypeByName("Example"))


Example = schema()


def features(payload):
    rows = {}
    for entry in Example.FromString(payload).features.feature:
        if entry.key in rows:
            raise ValueError("duplicate feature")
        (field,values), = entry.value.ListFields()
        rows[entry.key] = values.value
    return rows


def checked(stream,block):
    import google_crc32c
    crc = google_crc32c.value(block)
    masked = (((crc>>15)|(crc<<17))+0xa282ead8)&0xffffffff
    if stream.read(4)!=masked.to_bytes(4,"little"):
        raise ValueError("TFRecord checksum")


def records(file):
    with file.open("rb") as f:
        while raw:=f.read(8):
            n = int.from_bytes(raw,"little")
            if len(raw)!=8 or not 0<n<=256*1024**2:
                raise ValueError("invalid record length")
            checked(f,raw)
            block = f.read(n)
            if len(block)!=n:
                raise ValueError("truncated record")
            checked(f,block)
            yield features(block)


def unpack(row):
    import cv2
    import numpy as np
    first,last = [list(row["steps/is_"+key]) for key in ("first","last")]
    n = len(first)
    if n<4 or first!=[1]+[0]*(n-1) or last not in ([0]*(n-1)+[1],[0]*(n-2)+[1,1]) or list(row["steps/is_terminal"])!=last:
        raise ValueError("episode boundaries")
    obs = "steps/observation/"
    data = {"step":np.arange(n),"instruction":np.asarray(row[obs+"natural_language_instruction"])}
    for key in ("robot_obs","actions","rel_actions_world","rel_actions_gripper"):
        prefix,width = (obs,15) if key=="robot_obs" else ("steps/action/",7)
        data[key] = np.array(row[prefix+key],dtype="f").reshape(n,width)
    for view,h,w in (("static",150,200),("gripper",84,84)):
        rgb,depth = "rgb_"+view,"depth_"+view
        images = [cv2.imdecode(np.frombuffer(b,"u1"),cv2.IMREAD_COLOR) for b in row[obs+rgb]]
        if any(x is None or x.shape!=(h,w,3) for x in images):
            raise ValueError("image shape")
        data[rgb] = np.stack(images)[...,::-1].copy()
        data[depth] = np.array(row[obs+depth],dtype="f").reshape(n,h,w)
    if any(len(x)!=n or (x.dtype.kind=="f" and not np.isfinite(x).all()) for x in data.values()):
        raise ValueError("frame alignment")
    return {k:x[:last.index(1)+1] for k,x in data.items()}


def collect(root,out):
    import json,hashlib,sys
    from pathlib import Path
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
    from benchmarks.demo_cache26 import digest
    import numpy as np
    info = json.loads((root/"info.json").read_text())
    counts = {s["name"]:s["shardLengths"] for s in info["splits"]}
    cache = root/"cache"
    cache.mkdir(exist_ok=True)
    rows,files,seen = [],{},{}
    for split,count in (("train",4),("test",2)):
        for i in range(count):
            part = "cal" if split=="train" and i==3 else split
            name = f"{split}.tfrecord-{i:05d}-of-{len(counts[split]):05d}"
            path = root/name
            files[name] = hashlib.sha256(path.read_bytes()).hexdigest()
            total = 0
            for total,row in enumerate(records(path),1):
                data = unpack(row)
                key = f"{part}-{i}-{total-1}"
                fingerprints = set()
                for state,act,a,b in zip(*(data[k] for k in ("robot_obs","actions","rgb_static","rgb_gripper"))):
                    fingerprints.add(hashlib.sha256(state.tobytes()+act.tobytes()).digest())
                    fingerprints.add(hashlib.sha256(a.tobytes()+b.tobytes()).digest())
                overlaps = sorted({seen[h] for h in fingerprints if h in seen})
                keep = all(k.startswith(part+"-") for k in overlaps)
                if keep:
                    for h in fingerprints:
                        seen.setdefault(h,key)
                    np.savez(cache/(key+".npz"),**data)
                rows.append(dict(key=key,split=part,file=name,record=total-1,steps=len(data["step"]),raw=len(row["steps/is_last"]),
                                 keep=keep,overlaps=overlaps,sha256=digest(cache/(key+".npz")) if keep else None))
                print(rows[-1],flush=True)
            if total!=int(counts[split][i]):
                raise ValueError("missing records")
    (out/"index.json").write_text(json.dumps(dict(source="taco_play/0.1.0",alignment="RLDS step",
                                                sha256=files,episodes=rows),indent=2))


if __name__=="__main__":
    import sys
    from pathlib import Path
    collect(*map(Path,sys.argv[1:]))
