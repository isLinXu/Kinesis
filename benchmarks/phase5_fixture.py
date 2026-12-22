"""Deterministic camera image generator. Ground truth is never given to the estimator."""
from functools import lru_cache
import cv2
import numpy as np

SIZE = (960, 720)
K = np.array([[840., 0, 480.], [0, 842., 360.], [0, 0, 1.]])
DIST = np.array([-.18, .055, .001, -.0007, 0.])
ANCHORS = ((-.45, .26), (.45, .26), (.45, -.26), (-.45, -.26), (.21, .09))
TOOL = (-.12, -.06, .0)


@lru_cache(maxsize=1)
def maps():
    x, y = np.meshgrid(np.arange(SIZE[0]), np.arange(SIZE[1]))
    coords = np.float32(np.stack([x, y], axis=-1))
    und = cv2.undistortPoints(coords.reshape(-1, 1, 2), K, DIST, P=K)
    return und.reshape(*coords.shape)


def lens(image):
    return cv2.GaussianBlur(cv2.remap(image, maps(), None, cv2.INTER_LINEAR, borderValue=235), (3, 3), .65)


def boards():
    grid = np.indices((7, 10)).sum(axis=0) % 2
    board = np.uint8(np.kron(grid, np.ones((80, 80)))*255)
    corners = np.float32([[-.125, -.0875, 0], [.125, -.0875, 0], [.125, .0875, 0], [-.125, .0875, 0]])
    src = np.float32([[0,0],[800,0],[800,560],[0,560]])-.5
    for i in range(18):
        rotation = np.array([.37*np.sin(1.8*i), .4*np.cos(.85*i), .17*np.sin(.7*i)])
        t = np.array([.132*np.cos(i*2.2), .091*np.sin(i*1.1), .575+.035*np.cos(i)])
        dst = cv2.projectPoints(corners, rotation, t, K, None)[0].reshape(-1,2)
        frame = cv2.warpPerspective(board, cv2.getPerspectiveTransform(src, dst), SIZE, borderValue=220)
        yield lens(frame), i >= 14


def scene(tcp, goal, *, hide=(), drift=0., offset=0.):
    image = np.full(SIZE[::-1], 235, np.uint8)
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    tags = {i: (*xy, 0.) for i, xy in enumerate(ANCHORS)}
    tags[4] = (ANCHORS[4][0]+drift, ANCHORS[4][1], 0.)
    tags[10] = (*goal, .06)
    tags[15] = (tcp[0]+TOOL[0]+offset, tcp[1]+TOOL[1], tcp[2])
    for code, (x, y, z) in tags.items():
        if code in hide:
            continue
        u, v = 480+840*x/(1.-z), 360-842*y/(1.-z)
        side = 30/(1.-z)
        patch = cv2.aruco.generateImageMarker(dictionary, code, 120)
        mat = np.float32([[side/120, 0, u-side*.5], [0, side/120, v-side*.5]])
        cv2.warpAffine(patch, mat, SIZE, dst=image, borderMode=cv2.BORDER_TRANSPARENT)
    return cv2.imencode(".jpg", lens(image), [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tobytes()
