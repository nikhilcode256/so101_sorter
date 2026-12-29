"""What the robot believes: where each cube and bin is, how big it is, how sure and how old that is, how high the table is, how far the cameras are off, where the hand is and
what hangs between the fingers.

The same code runs on the robot and in the practice world, so the hand learns with exactly the knowledge it will have later.
A picture is never simply "the state". It gives lines of sight, on which things must lie, and how big they look; together they pull at everything that is not known exactly: the
places, the sizes, the height of the table, and the small errors of both cameras' own places (the phone was found from a picture, the camera on the hand sits in a printed
part). So one good look from the hand at one thing also puts right what the phone says about all the others, and nothing has to be measured beforehand.
Things stand on something (gravity) unless the fingers hold them. There is no list of failures here: a cube that slipped, a bin that was pushed and a person who moved something
are all the same thing, namely pictures that disagree with the belief.

Everything in metres and radians, in the arm's own frame. Objects 0..2: cubes red, green, blue (place = middle); 3..5: bins (place = middle of the underside).
"""
import numpy as np

import armfile

FIX = np.array([-.0079, 0., -.0955])                      # inner face of the fixed finger near its tip, in the gripper's frame; the middle of a gripped cube is half a cube further along x
PAN = np.array([.0388, 0.])                               # the arm turns about this point
LO = np.radians(np.array([-70., -105, -98, -50, -171]) + [3.9, -.3, -7.5, -1., -86.4]) + .02 + np.radians(armfile.SHORT_LO)      # joint range (model angles): the same for every arm, less where this one turns less far
HI = np.radians(np.array([70., 88, 98, 102, 75]) + [3.9, -.3, -7.5, -1., -86.4]) - .02 - np.radians(armfile.SHORT_HI)
MID = np.radians(np.array([0., -8.5, 0., 26., -48.]) + [3.9, -.3, -7.5, -1., -86.4])          # middle of the joints' range on the arm the networks were trained with: they count angles from there, on every arm
GAP = np.array([[0., 1.5], [9.1, 16.], [40.3, 55.], [61.2, 67.], [87.2, 80.], [97.6, 85.]]) / [100, 1e3]      # share the gripper is open -> free width between the fingertips
STUCK = .035                                              # fingers this much wider open than told: something is between them
MEMORY = 8                                                # decisions the hand's own path is remembered, to set late pictures right
LEAST = .05                                               # an answer that is right with less chance than this pulls at nothing
FLOOR = .003                                              # thickness of a bin's bottom
FAR = .55                                                 # m from the arm's base: whatever a picture shows beyond that is none of our things
PHONE, WRIST = 0, 1
SHIFT, TURN, HANDEYE, Z, SIZE, HABIT, KIND, LENS, N = slice(18, 21), slice(21, 24), slice(24, 27), 27, slice(28, 34), slice(34, 70), slice(70, 78), 78, 79      # what is unknown beside the 6 places: phone's shift and turn, turn of the camera on the hand, height of the table, half widths of the 6 things, and by how much the eyes
# are wrong about each thing for as long as the view stays the same: sideways and upwards (m) and in its size (share), for the phone and for the hand's camera. The hundredth picture of a table on which nothing moves tells nothing that the first did not
WRONG = np.array([[[.0025, .0025, .06]] * 3 + [[.0035, .0075, .08]] * 3, [[.0020, .0026, .06]] * 3 + [[.0100, .0130, .13]] * 3])      # how large these errors are (measured in a simulator the eyes had not been trained in)
ALWAYS = np.array([[[.001, .04], [.004, .06]], [[.001, .05], [.006, .10]]])      # and by how much for all cubes, all bins alike, whatever the view: upwards (m) and in size (share); phone, hand's camera
STAYS = .997, .04                                         # share of the phone's error that is left after a decision; m the hand's camera moves until its error is a new one
DIAG = np.arange(N)
SURE = np.array([[.97, .97], [.92, .6]])                  # how often the eye is right when it says that it sees a cube, a bin: phone, hand's camera. Only used when a picture does not say how sure it is itself
BLIND = np.array([[4., 4.], [2., 2.]])                    # how much it says when a camera shows bare table where a cube, a bin should stand (log odds, measured in runs with drawn pictures: evidence.py)
SHOWN = np.array([[.9, .9], [.45, .3]])                   # and when it shows the thing's own colour there: less, for where the eye takes something else for the thing it also sees its colour
PARTS = .75 * np.r_[[[0., 0.]], [[np.cos(a), np.sin(a)] for a in np.arange(6) * np.pi / 3]]      # parts of a thing at which a picture is asked: a cube that lies where the middle of a bin should be hides that middle, but not all of the bin
INTO, OVER = 1.8, .01                                     # how much it says when a camera looks into a bin and sees its floor where a cube should lie, or the cube's colour there; m by which it must look over the rim for that
MOVED = .001, .02                                         # chance per decision that a thing is moved: by somebody, then to any place, and beside the hand, then mostly a little
NEAR, ODD = .05, .2                                       # m that the hand's pushes and a fall usually move a thing; share of them that end up anywhere
TABLE, SLIP = .3, 3.                                      # m2 on which a thing can be; wrong answers of the eye heap up at a few places: so much more often they name one of these than any other spot
WORDS = slice(0, 2), slice(2, 6)                          # how many statements about one thing are kept: phone (always the same view, so a second one can only contradict), hand's camera (other views)
STEP = .2                                                 # s between two decisions
FALL = .018, .12                                          # a cube that was let go comes to rest about so far from where it should fall (m), and so much more per metre of height
LANDS = 1., 2.5                                           # how sure it is that a cube that was let go lies where it should, before anybody has seen it there (log odds): anywhere, and over its bin (it lies in it 92 to 96 times of a hundred: released.py)
PHONES = np.r_[18:24, 78]                                 # all that is unknown about the phone: shift, turn, lens (log of its focal length)
THINGS = np.r_[0:18, 28:70]                               # what is unknown about the things, not about cameras and table
OWN = np.array([np.r_[3 * i:3 * i + 3, 28 + i, 34 + 3 * i:37 + 3 * i, 52 + 3 * i:55 + 3 * i] for i in range(6)])      # what is unknown about each thing alone: place, size, the errors of the phone's and of the hand's eye about it
WITH = np.c_[OWN, np.tile(np.r_[18:28, 70:79], (6, 1))]     # and what all have in common: 10 phone's shift, 13 its turn, 16 turn of the hand's camera, 19 table, 20 general errors of the eyes, 28 lens
COMMON = np.setdiff1d(np.arange(N), THINGS)
WHOSE = np.r_[4:10, 20:29]                                # those of them that are errors of eyes and lens
STAND = np.zeros((1, 29)); STAND[0, [2, 19]] = 1, -1       # height of a thing over the table
NOBS = 84
LOST = .045                                               # m: a place known worse than this is looked for on the map
CELLS = np.array([[PAN[0] + .035 * i, .0404 * j + .0202 * (i % 2)] for i in range(-2, 14) for j in range(-12, 13)])      # places on the table, 4 cm apart, where a lost thing can be
CELLS = CELLS[(lambda d: (np.hypot(d[:, 0], d[:, 1]) > .10) & (np.hypot(d[:, 0], d[:, 1]) < .43) & (np.abs(np.arctan2(d[:, 1], d[:, 0])) < 1.35))(CELLS - PAN)]
BESIDE = (np.hypot(*(CELLS[:, None] - CELLS[None]).transpose(2, 0, 1)) < .05).astype(float)
WHERE = np.array([[.02, .02, .42, .54], [.80, .02, .11, .07], [0., 0., .5, .5]])      # where lost things are found (practice world, scratch: lostwhere.py): in their own bin, in another one, within 8 cm of where they were thought to be, anywhere; rows: a cube the fingers never held, one they held before, a bin
FOUND = .8                                                # a lost thing counts as found when everything else together is less likely than the rest of this

HOW = .70, .12, .12, .015, .04                              # how things usually are, before any picture: a cube stands on the table, lies in a given bin (each), stands on a given other cube (each), hangs on a given rim (each), or is higher than all that for a reason nobody knows
ASIDE = .012                                               # m by which a line of the hand's camera misses that of the phone's at a cube that surely lies on the table (measured on 8 real recordings, 27 Dec: half of them miss by 7 to 28 mm)
HIGHER = np.arange(.0125, .16, .0125)                     # m over the table at which it is tried whether a cube stands on something unknown
ASTRIDE, AGREE, HEAVY = .0065, .006, 1.5                   # m that cubes on each other are usually apart sideways; m by which two lines from the same camera disagree; how much more another way of standing must be likely (log odds) before it is believed
HEIGHT = .003                                                               # m that a height measured from the outline is off
FRONT = 3.                                                # how much it says (log odds) that the lower edge of a cube shows its own colour where the cube below, or in front of it, would show
DENIED = -.8                                              # below this (it takes two answers) the second opinion speaks against a thing standing where it is believed to be (log odds)


def tells(cam, k, own, bare, cubes, seen, least):
    """what a picture says about whether a thing (k: 0 cube, 1 bin) stands at a place, as log odds, by how many of its parts show its own colour, the bare table, any cube, and how many are not hidden (at least `least` must not be)"""
    n = np.maximum(seen, 1); o, b, c = own / n, bare / n, (cubes - own * (k == 0)) / n; return np.where(seen < least, 0., np.where(o >= .3, SHOWN[cam, k], -BLIND[cam, k] * np.maximum(np.minimum(b / .3, 1), .5 * (c > .5)) * (1 - o / .3)))


def i_was(b): return getattr(b, "was", -1)


class Belief:
    def __init__(self, half, br, bh, sq, tz, est, sd=.05, yaw=None, phone_sd=(.005, .008, .01), hand_sd=.012, tz_sd=.003, size_sd=.25, high_sd=.4):
        """half: half edge of the cubes; br, bh, sq: half width at the rim, height, square or round (0..1); size_sd, high_sd: how good these are, as a share; tz: height of the table; est: (6, 3)
        first guess of the places, sd: how good it is; phone_sd: errors of the phone's place (m) and direction (rad), focal length (share), or all of them as 7 x 7"""
        self.y = np.zeros(N); self.y[:18] = np.asarray(est, float).ravel(); self.y[Z] = self.z0 = tz; self.y[SIZE] = np.r_[half, br]; self.est = self.y[:18].reshape(6, 3); self.half, self.br = self.y[28:31], self.y[31:34]          # windows into y
        self.set_size = None                                                  # half edge of the cubes of this set, as measured on several of them at once, and how often
        self.solid = [None] * 3                                               # each cube's place as measured from its outline (live/solid.py): place, how many times in a row, the doubt at that time
        self.on, self.up = np.full(3, -1), np.zeros(3)          # what each cube stands on: -1 the table or the bottom of a bin (its place tells which), 0..2 that cube, 3 something else, a rim or a thing nobody knows, up m over the table
        self.heard = None          # which things the second opinion has judged where they are now; None: there is no second opinion
        self.knocks = 0; self.let = np.full(6, 99.); self.bh, self.sq = np.array(bh, float), np.array(sq, float); self.high_var = (high_sd * self.bh)**2; v = np.zeros(N); v[:18] = np.repeat(np.broadcast_to(np.asarray(sd, float)**2, 6), 3); p = np.ndim(phone_sd) > 1; v[PHONES] = 0. if p else np.repeat(np.square(phone_sd), [3, 3, 1]); v[HANDEYE] = hand_sd**2; v[Z] = tz_sd**2; v[SIZE] = (size_sd * self.y[SIZE])**2; v[HABIT] = WRONG.ravel()**2; v[KIND] = ALWAYS.ravel()**2; self.P = np.diag(v); self.P[np.ix_(PHONES, PHONES)] += phone_sd if p else 0.
        self.age = np.zeros(6); self.yaw = np.zeros(6) if yaw is None else np.array(yaw, float); self.gone = np.zeros(6); self.path = []; self.cling, self.off, self.stuck, self.jaw = -1, np.zeros(3), False, None; self.map = {}; self.goal = {}; self.clue = {}; self.had = np.zeros(3, bool)
        self.words, self.risk, self.near, self.view = np.zeros((6, 6, 12)), np.zeros(6), np.zeros(6), None          # what the cameras said about each thing lately, whether it was believed or not: place of the camera, direction, doubt, how sure, risk then, 1, camera, small risk then; how likely it is that each thing was moved since the start (summed up): to any place, and a little; what the phone shows where
        self.x, self.R = np.zeros(3), np.eye(3); self.rival, self.trust, self.viewed = np.full(6, -9.), np.zeros((6, 4)), np.full((6, 3), np.nan)          # how much speaks for another place of each thing, as log odds against the believed one; how well the eyes vouch for each thing being where it is believed to be (log odds): the hand's views before, its present view, the phone; from where the hand's camera saw it last

    @property
    def tz(self): return self.y[Z]
    @property
    def var(self):
        """how well each place is known: the worst direction on the table counts. The phone looks at the table from the side, so along its sight a place is known two or three times worse than across"""
        i = np.arange(0, 18, 3); a, b, c = self.P[i, i], self.P[i + 1, i + 1], self.P[i, i + 1]; return (a + b) / 2 + np.sqrt((a - b)**2 / 4 + c * c)

    def own(self, i, sd):
        """object i starts afresh: nothing that was learnt about the others says anything about it"""
        s = np.r_[3 * i:3 * i + 3, 34 + 3 * i:37 + 3 * i, 52 + 3 * i:55 + 3 * i]; self.P[s] = 0; self.P[:, s] = 0; self.P[s, s] = np.r_[np.broadcast_to(np.square(sd), 3), WRONG[:, i].ravel()**2]; self.y[s[3:]] = 0; self.trust[i], self.viewed[i], self.rival[i] = 0., np.nan, -9.
        if self.heard is not None: self.heard[i] = False

    # ------------------------------------------------------------ the hand
    def tip(self, h=.0187, x=None, R=None):
        """where the middle of a cube of half width h is when the fingers hold it"""
        x, R = (self.x, self.R) if x is None else (x, R); return x + R @ np.array([FIX[0] + h, 0., FIX[2]])

    def hand(self, x, R, jaw, jaw_told, low):
        """once per decision: the hand's place by the joints, how far the fingers are open and were told to be, height of the lowest finger corner over the arm's zero"""
        moved = float(np.linalg.norm(x - self.x)) if self.path else 0.; self.x, self.R = x, R; self.path = [(x, R), *self.path[:MEMORY - 1]]; self.stuck = bool(jaw_told < jaw - STUCK); still = self.jaw is None or self.jaw - jaw < .03; self.jaw = jaw; c = self.tip()
        d = np.linalg.norm(self.est[:3] - c, axis=1); flat = np.linalg.norm(self.est[3:, :2] - c[:2], axis=1); near = np.concatenate([d < self.half * 1.4 + .035, (flat < self.br * 1.2 + .035) & (low < self.est[3:, 2] + self.bh + .01)])
        self.P[DIAG[:18], DIAG[:18]] += np.repeat((.0006 + near * (.002 + .5 * min(moved, .02)))**2, 3); self.P[DIAG[HANDEYE], DIAG[HANDEYE]] += .0010**2 * (self.P[24, 24] < .012**2); self.P[DIAG[TURN], DIAG[TURN]] += .0002**2; self.P[DIAG[SHIFT], DIAG[SHIFT]] += .0001**2
        f = np.ones(N); f[34:52] = STAYS[0]; f[52:70] = np.exp(-moved / STAYS[1]); self.y *= f; self.P *= f * f[:, None]; self.P[DIAG[HABIT], DIAG[HABIT]] += (1 - f[HABIT]**2) * WRONG.ravel()**2
        t = self.trust.sum(1); q = MOVED[0] + near * MOVED[1] * min(1., .2 + moved / .01) * np.r_[np.where(self.inside(), .2, 1.), 1., 1., 1.]; p = (1 - q) / (1 + np.exp(-np.maximum(t, .1))); self.trust *= np.where(t > .1, np.maximum(np.log(p / (1 - p)), 0.) / np.maximum(t, .1), 1.)[:, None]          # it may have been moved since the eyes vouched for its place (hardly out of its bin)
        self.rival = np.maximum(self.rival - .5, -9.); self.age += 1; self.let += 1; self.risk += MOVED[0] + near * ODD * MOVED[1]; self.near += near * MOVED[1]; width = np.interp(jaw, GAP[:, 0], GAP[:, 1])
        if self.cling >= 0 and (not self.stuck or width < 1.1 * self.half[self.cling]):                     # nothing between the fingers any more: it falls
            i = self.cling; self.cling = -1; self.let[i] = 0; deep = min(max(self.est[i, 2] - self.under(i), 0.), .25); go = 1.2 * (x - self.path[1][0])[:2] / STEP * np.sqrt(2 * deep / 9.81) if len(self.path) > 1 else np.zeros(2); self.est[i, :2] += go * min(1., .06 / max(np.hypot(*go), 1e-6)); self.on[i] = self.over(i); self.est[i, 2] = self.under(i); s = FALL[0] + FALL[1] * deep          # it flies on with the hand's speed, jumps and rolls (measured in the practice world)
            self.own(i, [s, s, .012]); self.words[i] = 0.; self.word(WRIST, i, self.est[i] + [0, 0, .5], np.array([0, 0, -1.]), s, .95); self.near[i] += .3; self.risk[i] += .02; self.trust[i, 0] = LANDS[int(np.hypot(*(self.est[i, :2] - self.est[3 + i, :2])) < self.br[i] - .3 * self.half[i])]
        elif self.cling < 0 and self.stuck and still:                       # told to close further, but the fingers stand still: something is between them
            i = int(np.argmin(d))
            if d[i] < self.half[i] + .025 and width > 1.1 * self.half[i]: o = R.T @ (self.est[i] - x); self.cling, self.off = i, np.array([FIX[0] + self.half[i], min(max(o[1], -.012), .012), min(max(o[2], FIX[2] - .012), FIX[2] + .03)])
        if self.cling >= 0 and i_was(self) != self.cling:                        # what stood on it comes along, slides or falls: nobody knows
            for k in np.flatnonzero(self.on == self.cling): self.on[k] = -1; self.est[k, 2] = self.under(k); self.own(k, .04)
        self.was = self.cling
        if self.cling >= 0: i = self.cling; self.on[i] = -1; self.solid[i] = None; self.had[i] = True; self.risk[i] += 1; self.est[i] = x + R @ self.off; self.own(i, .005)
        self.stand()

    def under(self, i):
        """height of the middle of thing i if it stands on what is below it: the table, or a bin's floor"""
        e = self.est; z = self.y[Z]
        if i > 2: return z
        j = self.on[i]
        if j >= 0: return z + self.half[i] + self.up[i] if j == 3 else e[j, 2] + self.half[j] + self.half[i]
        d = np.hypot(e[3:, 0] - e[i, 0], e[3:, 1] - e[i, 1]); j = int(d.argmin()); return (max(e[3 + j, 2], z) + FLOOR if d[j] < self.br[j] - .3 * self.half[i] else z) + self.half[i]

    def over(self, i):
        """the cube on whose top cube i comes to rest when it falls straight down; -1: none"""
        d = np.hypot(*(self.est[:3, :2] - self.est[i, :2]).T); ok = (d < .8 * self.half[:3]) & (self.est[:3, 2] < self.est[i, 2]) & (np.arange(3) != i) & (np.arange(3) != self.cling) & (self.var[:3] < .02**2); return int(np.where(ok, self.est[:3, 2], -9).argmax()) if ok.any() else -1

    def loaded(self):
        """on which cubes does another one lie, wholly or partly? (3)"""
        e, h = self.est[:3], self.half[:3]; known = (self.var[:3] < LOST**2) & (np.arange(3) != self.cling); d = np.abs(e[:, None, :2] - e[None, :, :2]).max(2); return ((d < .8 * (h[:, None] + h)) & (e[None, :, 2] - e[:, None, 2] > .55 * (h[:, None] + h)) & known[None] & ~np.eye(3, dtype=bool)).any(1)

    def carries(self, j, i):
        """does cube j stand on cube i, directly or on others?"""
        for _ in range(3):
            if j == i: return True
            j = self.on[j]
            if not 0 <= j < 3: return False
        return True

    def measured(self, i, p, half=None, up=.007, every=None):
        """the slow eye has measured cube i in 3-D from its outline: at p. Once can be a slip, twice at the same height is not"""
        o = self.solid[i]; now = self.risk[i] + self.near[i]; same = o is not None and now - o[2] < .5 and abs(o[0][2] - p[2]) < .012 and np.hypot(*(o[0] - p)[:2]) < .03; self.solid[i] = (np.asarray(p, float), o[1] + 1 if same else 1, now, up, every or (np.array([p[2]]), np.zeros(1)))
        if same and half is not None: self.y[28 + i] += .7 * (half - self.y[28 + i])

    def perch(self, look=None):
        """What does each cube stand on? One camera sees only a line on which it lies: low and far, or high and near. So every way in which it can stand is tried: on the table or in a bin, on each other cube, on a rim,
        or at any height on something nobody knows. Each way gives a place on that line. It counts by how usual it is, by how well all that the cameras said lately fits this place, and by how exactly it comes to
        lie over what should carry it: a cube that seems to stand on the table so far behind another one that both are in line exactly as if they stood on each other, does stand on it"""
        z0 = self.y[Z]; e = self.est; var = self.var
        for i in range(3):
            if i == self.cling or var[i] > LOST**2: continue
            Q = self.words[i]; Q = Q[(Q[:, 9] > 0) & (np.abs(Q[:, 5]) > .08)]; ph = Q[Q[:, 10] == PHONE]; M = self.solid[i]; gm = 0. if M is None else 1 - np.clip(2 * (self.risk[i] + self.near[i] - M[2]), 0, 1); M = M if gm > .1 else None; own = []
            if M is not None and self.view is not None:                          # the outline measured by the slow eye is a line of sight as well, and a sharper one
                o = self.view[1]; d = M[0] - o - self.y[SHIFT]; d = d / np.sqrt(d @ d); own = [np.r_[o, d - np.cross(self.y[TURN], d), .006 if M[1] == 1 else .004, .8 if M[1] == 1 else .99, M[2] - self.near[i], 1., PHONE, self.near[i]]]; own = [np.resize(np.r_[own[0], np.zeros(max(Q.shape[1] - 12, 0))], Q.shape[1])] if abs(d[2]) > .08 else []
            Q = np.concatenate([np.reshape(own, (-1, Q.shape[1])), ph[np.argsort(-ph[:, 8], kind="stable")[:1]], Q[Q[:, 10] == WRIST]]); g = 1 - np.clip(self.risk[i] - Q[:, 8] + self.near[i] - Q[:, 11], 0, 1); Q, g = Q[g > .1], g[g > .1]
            if not len(Q): continue
            mine = (Q[:, 10] == PHONE)[:, None]; o = Q[:, :3] + mine * self.y[SHIFT]; w = Q[:, 3:6] + mine * np.cross(self.y[TURN], Q[:, 3:6]); w = w / np.sqrt((w * w).sum(1))[:, None]; s2 = Q[:, 6]**2 + .005**2 + (Q[:, 10] == WRIST) * ASIDE**2; B = np.eye(2) - w[:, :2, None] * w[:, None, :2]; sure = g * Q[:, 7]; h = self.half[i]
            J = [j for j in range(3) if j not in (i, self.cling) and var[j] < LOST**2 and not self.carries(j, i)]; hang = [j for j in range(3) if var[3 + j] < LOST**2]
            m = 0 if M is None else 1; known_ = 1 + len(J) + len(hang) + m
            way = [-1, *J, *[3] * (len(hang) + m + len(HIGHER))]; tall = np.r_[z0 + h + .5 * FLOOR, [e[j, 2] + self.half[j] + h for j in J], [e[3 + j, 2] + self.bh[j] + .35 * h for j in hang], [M[0][2]] if m else [], z0 + h + HIGHER]; n = len(way)
            c = o[None, :, :2] + ((tall[:, None] - o[None, :, 2]) / w[None, :, 2])[:, :, None] * w[None, :, :2]; I = (sure / s2)[:, None, None] * B; best_ = None
            for start in (None, 0):                                              # once from all lines together, once from the first: the best one counts
                p = None if start is None else c[:, 0]
                for turn_ in range(1 if len(Q) < 2 else 4):
                    if p is None: true = np.ones((n, len(Q)))
                    else: r = p[:, None] - c; f = sure * TABLE / (2 * np.pi * s2) * np.exp(-.5 * np.einsum("hqa,qab,hqb->hq", r, B, r) / s2); true = np.maximum(f / (f + (1 - sure) * SLIP), 1e-4)          # a line that does not agree with the rest is a slip of the eye, and is not averaged in
                    A = np.einsum("hq,qab->hab", true, I) + np.eye(2) * 1e-3; y = np.einsum("hq,qab,hqb->ha", true, I, c) + 1e-3 * c[:, 0]
                    for k, j in enumerate(J, 1): v = 1 / (ASTRIDE**2 + AGREE**2 + .25 * min(var[j], .03**2)); A[k] += np.eye(2) * v; y[k] += v * e[j, :2]
                    p = np.linalg.solve(A, y[:, :, None])[:, :, 0]
                r = p[:, None] - c; r2 = np.einsum("hqa,qab,hqb->hq", r, B, r); fit = np.log(sure * TABLE / (2 * np.pi * s2) * np.exp(-.5 * r2 / s2) + (1 - sure) * SLIP).sum(1)
                if best_ is None: best_ = [fit, p, A, r2]
                else: k = fit > best_[0]; best_ = [np.where(k.reshape(-1, *[1] * (a.ndim - 1)), a, b) for a, b in zip((fit, p, A, r2), best_)]
            fit, p, A, r2 = best_; fit = fit - .5 * np.log(np.linalg.det(A)) + np.log(2 * np.pi)
            d = np.hypot(p[:, None, 0] - e[3:, 0], p[:, None, 1] - e[3:, 1]); known = var[3:] < LOST**2; off = np.sqrt(np.minimum(var[3:], .015**2)); edge = lambda x: 1 / (1 + np.exp(-1.7 * (d[0] - x) / (off + 1e-4))); wall = (known * (edge(self.br - .3 * h) - edge(self.br + .7 * h))).max(); a = np.full(n, 1e-9); q = .5 * self.br          # wall: how likely a bowl's wall is where the cube would stand. The bowl's own place is not exact either; q = .5 * self.br
            a[0] = HOW[0] / TABLE * (1 - .85 * wall) + (known * HOW[1] / (2 * np.pi * q * q) * np.exp(-.5 * (d[0] / q)**2)).sum()
            for k, j in enumerate(J, 1): v = ASTRIDE**2 + AGREE**2 + .25 * min(var[j], .03**2); a[k] = HOW[2] / (2 * np.pi * v) * np.exp(-.5 * ((p[k] - e[j, :2])**2).sum() / v)
            for k, j in enumerate(hang, 1 + len(J)): v = np.hypot(.5 * h, off[j]); a[k] = HOW[3] / (2 * np.pi * self.br[j] * v * 2.507) * np.exp(-.5 * ((d[k, j] - self.br[j]) / v)**2)
            a[known_ - m:] = HOW[4] / TABLE; a[known_:] /= len(HIGHER); L = fit + np.log(a + 1e-9)
            if m: L -= gm * .5 * np.minimum((((tall[:, None] - M[4][0]) / HEIGHT)**2 + M[4][1]).min(1), (8. if M[1] == 1 else 18.) * min(1., .016 / max(M[3], .001))**2)          # not only the best height counts but how well every other fits. And 1 measurement in 20 was a slip (101 labelled cubes), 1 in 4 where it was unsure (over 16 mm): so no height is impossible
            for k, j in enumerate(J, 1): L[k] += self.front(i, j, np.r_[p[k], tall[k]], look)
            fits = ((r2 < 6 * s2) & (sure > .5))[known_:]; apart = np.sqrt(((Q[:, None, :3] - Q[None, :, :3])**2).sum(2)) > .02; new = np.array([[f[q] and not (f[:q] & ~apart[q, :q]).any() for q in range(len(Q))] for f in fits])          # two looks from the same spot are one witness, not two
            L[known_:][new.sum(1) < 3] = -99.          # two lines nearly always come close to each other somewhere: a height that nothing explains takes three
            now = self.on[i]; mine = [k for k in range(n) if way[k] == now and (now != 3 or abs(tall[k] - z0 - h - self.up[i]) < .02)]; k = int(L.argmax()); best = max(L[mine], default=-99.)
            if k in mine or L[k] < best + HEAVY: continue
            self.on[i] = way[k]; self.up[i] = tall[k] - z0 - h; S = np.linalg.inv(A[k]); t = self.trust[i].copy(); self.est[i] = [*p[k], tall[k]]; self.est[i, 2] = self.under(i); self.own(i, [np.sqrt(S[0, 0]) + .003, np.sqrt(S[1, 1]) + .003, .005 if way[k] < 3 else .012]); self.trust[i] = .5 * np.maximum(t, 0.)

    def front(self, i, j, p, look=None):
        """if cube i stood on cube j at p, its lower edge would show; if it stood behind j, the top of j would show there, and if it lay in a bin behind j, the bin's wall. -> log odds by what the cameras show there"""
        L = 0.; h = self.half[i]
        for v in (self.view, look):
            if v is None: continue
            shows, eye = v; n = eye[:2] - p[:2]; far = np.hypot(*n)
            if far < .05: continue
            n = n / far; t = np.array([-n[1], n[0]]); C = shows(np.array([[*(p[:2] + .9 * h * n + a * h * t), p[2] + b * h] for a in (-.45, 0., .45) for b in (-.7, -.4)])); see = C < 7
            if see.sum() >= 3: L += FRONT * (2 * (C[see] == i + 1).mean() - 1)
        return L

    def stand(self):
        """whatever the fingers do not hold stands on something. The higher over that the pictures put it, the less this counts (things can lie on others); below it nothing can be"""
        I = np.array([i for i in range(6) if i != self.cling]); y = np.array([self.under(i) for i in I]) - self.est[I, 2]; self.learn(I, np.broadcast_to(STAND, (len(I), 1, 29)), y[:, None], .004 * (1 + np.minimum(np.maximum(-y, 0) / .012, 9.)**2)[:, None])

    # ------------------------------------------------------------ the eyes
    def learn(self, I, H, y, sd):
        """measured numbers about the things I: for each of them H @ (what WITH names) is y more than believed, with errors sd. What one good look says about one thing also puts right the others, as far as the same
        error of a camera's place is in both. The cameras' places and the table's height themselves count with their doubt and stay as they are: otherwise one thing that behaves oddly, a tipped bin say, would bend them"""
        k, n, _ = H.shape; G = np.zeros((k, n, N)); r, c = np.ogrid[:k, :n]; G[r[:, :, None], c[:, :, None], WITH[I][:, None]] = H; G = G.reshape(k * n, N); A = G @ self.P; S = A @ G.T; S[np.arange(k * n), np.arange(k * n)] += (sd * sd).ravel(); K = np.linalg.solve(S, A); self.y[THINGS] += y.ravel() @ K[:, THINGS]
        D = A.T @ K; D[COMMON[:, None], COMMON] = 0.; self.P -= (D + D.T) / 2; np.clip(self.half, .008, .03, out=self.half); np.clip(self.br, .025, .09, out=self.br)

    def outline(self, H, z, sd):
        """the arm's own outline in the phone's picture (live/armsight.py): numbers z = H @ (shift, turn, lens) of the phone, with errors sd"""
        y = z - H @ self.y[PHONES]; A = np.zeros((len(z), N)); A[:, PHONES] = H; v = np.einsum("ij,jk,ik->i", A, self.P, A)
        if (y * y / (v + sd * sd)).mean() > 9: self.knock()
        B = A @ self.P; S = B @ A.T; S[range(len(y)), range(len(y))] += sd * sd; K = np.linalg.solve(S, B); self.y += y @ K; P = self.P - B.T @ K; self.P = (P + P.T) / 2          # what the phone has shown moves with it

    def knock(self): self.knocks += 1; self.words[:, WORDS[PHONE]] = 0.; self.P[DIAG[SHIFT], DIAG[SHIFT]] += .04**2; self.P[DIAG[TURN], DIAG[TURN]] += .08**2          # the phone does not stand where it stood

    def picture(self, cam, eye, way, things, sd, size, size_sd=.06, high=None, high_sd=.15, yaw=None, square=None, hand=None, shows=None, axis=None, old=.5, sure=None, cov=None, again=True):
        """everything one picture shows. cam: PHONE or WRIST; eye: place of the camera; things: which objects; way: (k, 3) directions in which their middles are seen; sd: error across the line
        at the object (m); size: how big they look, half width divided by distance; high: height of the bins (m, nan if not seen); size_sd, high_sd: errors of these as a share; square: 0..1;
        hand: place and rotation of the hand when the picture was taken (pictures come late); shows: function (n, 3) places -> what the picture shows there: 0 bare table, 1..6 one of the things,
        else something in the way or outside the picture; axis: where the phone looks (for the error of its lens); old: decisions since the picture was taken;
        sure: chance that each answer is right; cov: (k, 2, 2) errors of the place on the table instead of sd, where they are not the same in all directions (else nan)"""
        I = np.asarray(things, int); k = len(I)
        sure = SURE[cam, (I > 2).astype(int)] if sure is None else np.broadcast_to(np.asarray(sure, float), k); sure = np.where(np.isnan(sure), SURE[cam, (I > 2).astype(int)], sure)
        if shows is not None and cam == PHONE: self.view = shows, np.asarray(eye, float)
        if k and (self.let[I] < old + .5).any():                               # taken before the fingers let go: that thing has fallen since
            j = np.flatnonzero(self.let[I] >= old + .5); cut = lambda v: None if v is None else np.broadcast_to(np.asarray(v, float), k)[j]; self.age[I[self.let[I] < old + .5]] = 0; way = np.asarray(way, float)[j]; cov = None if cov is None else cov[j]; sd, size, size_sd, high, high_sd, yaw, square, sure = (cut(v) for v in (sd, size, size_sd, high, high_sd, yaw, square, sure)); I = I[j]; k = len(I)
        if hand is None: hand = self.path[0]
        seen_from = np.asarray(eye, float); six = self.sight(cam, np.arange(6), self.est, shows, seen_from) if again and shows is not None else np.zeros(6)          # what the picture shows where things are believed to be
        if not k: return self.notice(cam, six, seen_from, shows) if again else None
        d = np.asarray(way, float); d = d / np.sqrt((d * d).sum(1))[:, None]; eye = np.repeat(np.asarray(eye, float)[None], k, 0); sd, size, size_sd, high_sd = (np.broadcast_to(np.asarray(v, float), k).copy() for v in (sd, size, size_sd, high_sd)); held = I == self.cling
        if held.any(): Q = self.R @ hand[1].T; eye[held] = self.x + (eye[held] - hand[0]) @ Q.T; d[held] = d[held] @ Q.T; sd[held] += .004 * (cam == PHONE)          # it has moved with the hand since then
        free = (~held)[:, None]; big = self.y[28 + I]; u = self.est[I] - eye - (self.y[SHIFT] * free if cam == PHONE else 0.); L = np.sqrt((u * u).sum(1))[:, None]; u /= L; u -= np.cross(self.y[TURN] * free if cam == PHONE else (hand[1] @ self.y[HANDEYE])[None], u); u /= np.sqrt((u * u).sum(1))[:, None]          # where the camera should see it. Everything is measured from this line, not from the one in the picture: its trembling would otherwise be taken for a sign that the thing is farther away, a little with every picture
        flat = np.hypot(u[:, 0], u[:, 1]); up = flat < .05; a = np.c_[-u[:, 1], u[:, 0], np.zeros(k)] / np.maximum(flat, .05)[:, None]; a[up] = np.array([1., 0, 0]) - u[up] * u[up, :1]; a /= np.sqrt((a * a).sum(1))[:, None]; b = np.cross(u, a)
        two = np.stack([sd, sd], 1)                                            # sideways and upwards
        if cov is not None: j = np.flatnonzero(cov[:, 0, 0] == cov[:, 0, 0]); two[j] = np.sqrt(np.stack([np.einsum("ij,ijk,ik->i", c[j, :2], cov[j], c[j, :2]) for c in (a, b)], 1) + .001**2)
        H = np.zeros((k, 3, 29)); r = np.arange(k); e = (big / L[:, 0])[:, None] * u; H[:, 0, :3], H[:, 1, :3], H[:, 2, :3], H[:, 2, 3] = a, b, e, -1.; h = 4 + 3 * cam; H[:, 0, h] = H[:, 1, h + 1] = 1.; H[:, 2, h + 2] = -big; h = 20 + 4 * cam + 2 * (I > 2); H[r, 1, h] = 1.; H[r, 2, h + 1] = -big          # sideways, upwards; looks as big as its half width divided by its distance
        if cam == PHONE: H[:, 0, 10:13] = -a * free; H[:, 1, 10:13] = -b * free; H[:, 2, 10:13] = -e * free; H[:, 0, 13:16] = -L * b * free; H[:, 1, 13:16] = L * a * free
        if cam == PHONE and axis is not None: g = (u @ axis) * ~held; H[:, 0, 28] = -L[:, 0] * (a @ axis) * g; H[:, 1, 28] = -L[:, 0] * (b @ axis) * g; H[:, 2, 28] = -big * ~held
        if cam == WRIST: H[:, 0, 16:19] = (-L * b) @ hand[1]; H[:, 1, 16:19] = (L * a) @ hand[1]
        W = WITH[I]; g = L[:, 0] / np.maximum((d * u).sum(1), .2); y = np.stack([(d * a).sum(1) * g, (d * b).sum(1) * g, big - size * L[:, 0]], 1) - (H[:, :, WHOSE] @ self.y[W[:, WHOSE]][:, :, None])[:, :, 0]; v = ((H @ self.P[W[:, :, None], W[:, None]]) * H).sum(2); odd = (((y[:, :2]**2 / (v[:, :2] + two**2)).sum(1) > 16) & ((y[:, :2]**2).sum(1) > .012**2) | (self.var[I] > LOST**2)) & again          # odd: cannot be where it is believed to be, or its place is not known at all. Asked only once: a thing that has just been put where this picture shows it stays there
        if again:
            for j in range(k): self.word(cam, int(I[j]), eye[j], d[j], sd[j], sure[j])
        told = sure; va, vb = (v[:, :2] + two**2).T; like = sure * TABLE / (2 * np.pi * np.sqrt(va * vb)) * np.exp(-.5 * (y[:, 0]**2 / va + y[:, 1]**2 / vb)); slip = (1 - sure) * SLIP; sure = like / (like + slip); says = np.log((like + slip) / (told + slip))          # an answer that fits what is believed is hardly ever a slip of the eye. says: how much it speaks for the believed place (log odds): a vague one, which would fit half the table, hardly at all
        s2 = (np.c_[two, size_sd * big]**2 + (1 - sure)[:, None] * v) / np.maximum(sure, .02)[:, None]; far = y * y / (v + s2); line = (far[:, 0] + far[:, 1]) / 9; s2 = (v + s2) * np.maximum(np.stack([line, line, far[:, 2] / 6], 1), 1) - v; ok = np.flatnonzero(~odd & (sure > LEAST))          # what fits badly counts less, so that no single picture can pull far
        if len(ok): self.learn(I[ok], H[ok], y[ok], np.sqrt(s2[ok])); self.age[I[ok[(sure[ok] > .5) & (says[ok] > 1)]]] = 0
        six[I[ok]] = np.clip(says[ok], 0., np.where(I[ok] > 2, 5., 3.5)) + np.minimum(six[I[ok]], 0.)          # an empty bin now and then seems to hold its cube, from the same place always; a bin that is not there at all is hardly ever seen
        for j in ok:
            i = I[j]
            if held[j]: self.off += .3 * (self.R.T @ (self.est[i] - self.x) - self.off); self.est[i] = self.x + self.R @ self.off
            if yaw is not None and yaw[j] == yaw[j]: s = np.pi / 2; self.yaw[i] += .6 * ((yaw[j] - self.yaw[i] + s / 2) % s - s / 2)
            if i > 2 and high is not None and high[j] == high[j]: n = i - 3; w = self.high_var[n] / (self.high_var[n] + (high_sd[j] * self.bh[n] + .002)**2); self.bh[n] = min(max(self.bh[n] + w * (high[j] - self.bh[n]), .008), .13); self.high_var[n] = max(self.high_var[n] * (1 - w), (.03 * self.bh[n])**2)
            if i > 2 and square is not None and square[j] == square[j]: self.sq[i - 3] += .1 * (square[j] - self.sq[i - 3])
        for j in np.flatnonzero(odd):
            if self.elsewhere(int(I[j]), cam, eye[j], d[j], sd[j], size[j], size_sd[j], hand, told[j], shows): six[I[j]] = 0.          # what spoke against the old place says nothing about the new one
        if again: self.notice(cam, six, seen_from, shows); self.perch((shows, seen_from) if cam == WRIST and shows is not None else None)

    def notice(self, cam, s, eye, shows):
        """s: how much a picture speaks for (+) or against (-) each thing being where it is believed to be: by the answers of the eye that fit, and by what it shows there. As long as a camera stands still it only
        repeats itself; seen from another place it says something new"""
        self.missing(cam, s, eye, shows); k = np.flatnonzero(s); t = self.trust
        if cam == WRIST: new = k[~(((self.viewed[k] - eye)**2).sum(1) < .04**2)]; t[new, 0] = np.clip(t[new, 0] + t[new, 1], -6, 6); t[new, 1] = 0.; self.viewed[new] = eye
        c = 1 if cam == WRIST else 2; t[k, c] += .35 * (s[k] - t[k, c])

    def second(self, s, judged=()):
        """a second opinion (live/second.py) on where the things are believed to be: s (6) log odds, 0: it says nothing; judged: which things it was asked about. It counts beside what the eyes vouch for, and where it contradicts them nothing is certain"""
        k = np.flatnonzero(s); self.trust[k, 3] += .4 * (s[k] - self.trust[k, 3])
        if self.heard is not None: self.heard[list(judged)] = True

    def denied(self): return self.trust[:, 3] < DENIED

    def doubt(self, i): self.own(i, .09); self.gone[i] = 3                       # its place counts as unknown from now on: it is looked for

    def word(self, cam, i, eye, d, sd, sure):
        """keeps what a camera says about thing i. The same again from the same view is no news; another place, or another view, is"""
        Q = self.words[i, WORDS[cam]]; far = np.sqrt(((self.est[i] - eye)**2).sum()); same = (Q[:, 9] > 0) & (((Q[:, :3] - eye)**2).sum(1) < .04**2) & (np.sqrt(((Q[:, 3:6] - d)**2).sum(1)) * far < 2 * np.hypot(sd, Q[:, 6]) + .005); j = int(same.argmax()) if same.any() else int((Q[:, 8] * Q[:, 9] - (Q[:, 9] == 0)).argmin()); Q[j] = [*eye, *d, sd, .7 * Q[j, 7] + .3 * sure if same.any() else sure, self.risk[i], 1., cam, self.near[i]]

    def fits(self, i, Q, p):
        """how well thing i at place p explains each of these statements (log): the eye was right, or it was wrong and could have named any place"""
        e, w = Q[:, :3], Q[:, 3:6]; mine = (Q[:, 10] == PHONE)[:, None]; e = e + mine * self.y[SHIFT]; w = w + mine * np.cross(self.y[TURN], w); v = p - e; c = (v * w).sum(1); s2 = Q[:, 6]**2 + .005**2; return np.log(Q[:, 7] * TABLE / (2 * np.pi * s2) * np.exp(-.5 * np.maximum((v * v).sum(1) - c * c, 0) / s2) + (1 - Q[:, 7]) * SLIP)

    def better(self, i, p, look=None):
        """log of the odds that thing i is at p and not where it is believed to be, from all the cameras said lately. Either it was moved in between: then what was said before that need not fit p, but how likely
        is a move in that time? Or it was never there: the less likely, the more often the eyes have vouched for it. p None: it is somewhere, but not where it is believed to be"""
        Q = self.words[i]; Q = Q[Q[:, 9] > 0]; Q = Q[np.argsort(-Q[:, 8])]; A = self.fits(i, Q, self.est[i]); here = 3. if i == self.cling else self.shown(i, self.est[i], look); t = float(self.trust[i].sum()); never = .05 * np.exp(-max(t, 0.))
        if p is None: here = here if i == self.cling else min(here, t); return float((np.append(0., np.cumsum(np.log(Q[:, 7] + (1 - Q[:, 7]) * SLIP) - A)) + np.log(np.append(np.minimum(self.risk[i] - Q[:, 8] + self.near[i] - Q[:, 11], 1.), never) + 1e-4)).max()) - here
        a = min(TABLE / (2 * np.pi * NEAR**2) * np.exp(-((p[:2] - self.est[i, :2])**2).sum() / (2 * NEAR**2)), 9.); D = np.cumsum(self.fits(i, Q, p) - A); since = np.log(np.append(np.minimum(self.risk[i] - Q[1:, 8], 1.) + a * np.minimum(self.near[i] - Q[1:, 11], 1.), never) + 1e-4); j = int((D + since).argmax()); return (D + since)[j] - np.log(TABLE / (2 * np.pi * (Q[:j + 1, 6].min()**2 + .005**2))) + self.shown(i, p, look) - here

    def shown(self, i, p, look=None):
        """what the pictures say for (+) or against (-) thing i standing at p, apart from what they recognised: bare table there speaks against it, another cube, or the floor of the bin in which it should lie; its own
        colour for it"""
        return sum(float(self.sight(cam, np.array([i]), np.asarray(p, float)[None], *v)[0]) for cam, v in ((PHONE, self.view), (WRIST, look)) if v is not None)

    def sight(self, cam, I, p, shows, eye):
        """the same for one picture and things I at the places p, as log odds; 0: something hides the place. eye: where the camera is. Asked are several parts of each thing"""
        e, z = self.est, self.y[Z]; q = p.copy(); q[:, 2] = z; r = np.arange(len(I)); half = self.y[28 + I]; d = np.hypot(p[:, None, 0] - e[3:, 0], p[:, None, 1] - e[3:, 1]); d[r[I > 2], I[I > 2] - 3] = 9.; j = d.argmin(1); b = self.br[j]; lies = (I < 3) & (d[r, j] < b - .3 * half) & (p[:, 2] < z + half + self.bh[j]); q[lies, 2] = np.maximum(e[3 + j, 2], z)[lies] + FLOOR + half[lies]
        n = eye[:2] - q[:, :2]; D = np.maximum(np.hypot(n[:, 0], n[:, 1]), 1e-6); n /= D[:, None]; u = q[:, :2] - e[3 + j, :2]; s = (u * n).sum(1); s = np.sqrt(np.maximum(s * s + b * b - (u * u).sum(1), 0)) - s; over = q[:, 2] + s * (eye[2] - q[:, 2]) / D - e[3 + j, 2] - self.bh[j] > OVER          # does the line of sight pass over the rim of the bin in which it should lie?
        A = np.repeat(q[:, None], len(PARTS), 1); A[:, :, :2] += PARTS * half[:, None, None]; A[:, :, 2] = np.where(lies, q[:, 2], np.where(I > 2, z + .5 * self.bh[I - 3], np.maximum(p[:, 2], z + half)))[:, None]; C = shows(A.reshape(-1, 3)).reshape(len(I), -1); c = C[:, 0]; k = (I > 2).astype(int)
        return np.where(lies, np.where(c == I + 1, np.where(over, INTO, SHOWN[cam, 0]), np.where(over & (c > 3) & (c < 7), -INTO, 0.)), tells(cam, k, (C == I[:, None] + 1).sum(1), (C == 0).sum(1), ((C > 0) & (C < 4)).sum(1) * (I < 3), (C < 7).sum(1), 3))

    def elsewhere(self, i, cam, eye, d, sd, size, size_sd, hand, sure, shows):
        """a picture shows thing i where it cannot be by the belief: has it moved, or is the eye mistaken?"""
        e, w = (eye + self.y[SHIFT], d + np.cross(self.y[TURN], d)) if cam == PHONE else (eye, d); z = self.y[Z] + (self.half[i] if i < 3 else 0.); far = self.y[28 + i] / max(size, 1e-3); s = (z - e[2]) / w[2] if w[2] < -.05 else far; p = e + min(s, 1.3 * far + .05) * w
        if np.hypot(p[0], p[1]) > FAR: return False
        if self.var[i] > LOST**2:                                               # one of many places where it could be
            if i not in self.map: self.lose(i)
            W = self.chances(i); n = len(CELLS)
            if W[:n][np.hypot(*(CELLS - p[:2]).T) < .06].sum() + W[n:][np.hypot(*(self.est[3:, :2] - p[:2]).T) < self.br].sum() < .5: return False
        else:
            r = self.better(i, p, (shows, eye) if cam == WRIST and shows is not None else None); M = self.solid[i] if i < 3 else None
            if M is not None and np.hypot(*(M[0] - p)[:2]) > .03: r -= (1 - np.clip(2 * (self.risk[i] + self.near[i] - M[2]), 0, 1)) * (2. if M[1] == 1 else 5.)          # the slow eye measured it, whole and in 3-D, and nobody touched it since: a single glimpse must not outweigh that, several may
            if r < 0: self.rival[i] = max(self.rival[i], r); return False
        if i == self.cling: self.cling = -1
        if i < 3: self.on[i] = -1; self.solid[i] = None
        self.est[i] = p; self.own(i, .12); self.stand(); self.picture(cam, eye, d[None], [i], sd, size, size_sd, hand=hand, sure=max(sure, .5), again=False); return True

    def missing(self, cam, s, eye, shows):
        """what a picture does not show is news too. A thing that should be there and is not is probably somewhere else: it gets lost, and is then looked for on a map of the table, on which
        every place that is seen to be bare is ruled out. What is left are the hidden places: behind a high bin, under the arm, in a wrong bin"""
        var = self.var; held = np.arange(6) == self.cling; out = (s < -.5) & ~held; now = (s > .5) & (var < LOST**2) | held | (self.age < 1) & ~out; self.gone = np.where(out, self.gone + 1, np.where(now, 0, self.gone))          # bare table where it should stand, or an empty bin; the third time in a row it is no longer an accident. A guess about a thing whose place is not known does not end the search
        for i in np.flatnonzero(out): away = self.gone[i] > 2 and self.better(i, None, (shows, eye) if cam == WRIST and shows is not None else None) > 0; self.P[DIAG[3 * i:3 * i + 3], DIAG[3 * i:3 * i + 3]] += (.025**2 if away else .001**2) * (var[i] < .10**2)
        if shows is None: return
        lost = [i for i in range(6) if not now[i] and var[i] > LOST**2]
        for i in [i for i in self.map if i not in lost]: del self.map[i], self.goal[i], self.clue[i]
        if lost: self.search(lost, eye, shows, cam)

    def lose(self, i):
        """from now on thing i is looked for. What is known at first is only where such things usually turn up. What was said about the old place no longer counts"""
        e = self.est; W = WHERE[2 if i > 2 else int(self.had[i])]; G = np.exp(-((CELLS - e[i, :2])**2).sum(1) / (2 * .08**2)); G = W[2] * G / max(G.sum(), 1e-9) + W[3] / len(G); b = np.full(3, W[1] / 2)
        if i < 3: b[i] = W[0]
        Q = self.words[i]; v = e[i] - Q[:, :3]; c = (v * Q[:, 3:6]).sum(1); Q[(v * v).sum(1) - c * c < (3 * Q[:, 6] + .01)**2] = 0.; self.map[i] = np.r_[G, b]; self.goal[i] = None; self.clue[i] = [np.r_[G, b], np.zeros((3, len(G) + 3)), np.full(3, 9.)]          # where to expect it; what the pictures said since: the hand's earlier views, its present view, the phone; from where the hand looks now

    def chances(self, i):
        """how likely lost thing i is at every place of the map, from everything: where such things turn up, what the pictures showed at these places, where the eyes named it"""
        z = self.y[Z]; n = len(CELLS); P = np.r_[np.c_[CELLS, np.full(n, z + (self.half[i] if i < 3 else 0.))], self.est[3:] + [0, 0, FLOOR + .015]]; G, L, _ = self.clue[i]; W = np.clip(L.sum(0), -8, 8); Q = self.words[i]; Q = Q[Q[:, 9] > 0]
        if len(Q): mine = (Q[:, 10] == PHONE)[:, None]; e = Q[:, :3] + mine * self.y[SHIFT]; w = Q[:, 3:6] + mine * np.cross(self.y[TURN], Q[:, 3:6]); v = P[:, None] - e; c = (v * w).sum(2); s2 = Q[:, 6]**2 + np.r_[np.full(n, .013**2), (.4 * self.br)**2][:, None]; old = np.clip(self.risk[i] - Q[:, 8] + self.near[i] - Q[:, 11], 0, .9); no = (1 - Q[:, 7]) * SLIP; W = W + np.log((1 - old) * (Q[:, 7] * TABLE * np.abs(w[:, 2]) / (2 * np.pi * s2) * np.exp(-.5 * np.maximum((v * v).sum(2) - c * c, 0) / s2) + no) + old * (Q[:, 7] + no)).sum(1)
        full = np.hypot(CELLS[:, None, 0] - self.est[3:, 0], CELLS[:, None, 1] - self.est[3:, 1]) - self.br < (.3 * self.half[i] if i < 3 else .7 * self.br[i - 3]); G = G.copy(); G[:n][(full & (self.var[3:] < LOST**2) & (np.arange(3, 6) != i)).any(1)] *= .02          # there stands another bin; what lies in it counts as "in that bin"
        W = G * np.exp(W - W.max()); return W / W.sum()

    def search(self, lost, eye, shows, cam):
        """what a picture shows says for every place on the table and in every bin whether a lost thing can be there. The same view twice says it only once. The belief goes to the likeliest place; when nothing else is
        left, that is where it is, even if nobody has seen it there"""
        z = self.y[Z]; e = self.est; n = len(CELLS); code = shows(np.r_[np.c_[CELLS, np.full(n, z)], e[3:] + [0, 0, FLOOR + .015]]); d = np.hypot(*(e[3:, :2] - eye[:2]).T); into = (eye[2] - e[3:, 2] - .018) * self.br / np.maximum(d, 1e-3) > self.bh - .018 + OVER          # does one see over the rim to where a cube would lie in the middle of the bin?
        near = np.exp(-np.hypot(*(np.r_[CELLS, e[3:, :2]] - self.tip()[:2]).T) / .5)
        for i in lost:
            if i not in self.map: self.lose(i)
            c, b = code[:n], code[n:]; S = np.zeros(n + 3); part = (lambda x: x) if i < 3 else (lambda x: BESIDE @ x); S[:n] = tells(cam, int(i > 2), part(1. * (c == i + 1)), part(1. * (c == 0)), part(1. * ((c > 0) & (c < 4))) * (i < 3), part(1. * (c < 7)), 1 if i < 3 else 3)          # a bin covers several cells
            if i < 3: S[n:] = np.where(into, np.where(b == i + 1, INTO, np.where((b > 3) & (b < 7), -INTO, 0.)), 0.)
            G, L, at = self.clue[i]
            if cam == WRIST:
                if ((at - eye)**2).sum() > .04**2: L[0] = np.clip(L[0] + L[1], -6, 6); L[1] = 0.; at[:] = eye
                L[0] *= .998; k = S != 0; L[1, k] += .35 * (S[k] - L[1, k])
            else: k = S != 0; L[2, k] += .35 * (S[k] - L[2, k])
            W = self.map[i] = self.chances(i); w = np.r_[BESIDE @ W[:n], W[n:]]; j = int((w * near).argmax()); g = self.goal[i]
            if g is not None and w[g] * near[g] > .7 * w[j] * near[j]: j = g
            if i < 3: self.on[i] = -1
            self.goal[i] = j; self.est[i] = [*(CELLS[j] if j < n else e[j - n + 3, :2]), z + (self.half[i] + FLOOR * (j >= n) if i < 3 else 0.)]; self.own(i, .09 if w[j] < FOUND else .03 if j < n else .45 * self.br[j - n])

    # ------------------------------------------------------------ what follows from it
    def state(self, m, told, last, refused=0., speed=0.):
        """everything the hand and the prediction work with, as one row of numbers (layout: live/model.py)"""
        return np.concatenate([m, told, self.y[:18], np.sqrt(self.var), self.age, self.yaw, self.half, self.br, self.bh, self.sq, [self.tz], np.arange(3) == self.cling, [self.stuck], last, [refused, speed]]).astype(np.float32)

    def inside(self):
        """by the belief: which cubes lie in their own bin, not held. A cube or bin that is only being looked for there does not count"""
        d = self.est[:3] - self.est[3:]; r = np.linalg.norm(d[:, :2], axis=1); v = self.var < LOST**2; return (r < self.br - .2 * self.half) & (d[:, 2] < self.bh + .9 * self.half) & (np.arange(3) != self.cling) & v[:3] & v[3:]

    def astray(self):
        """for each cube the bin of another one that it lies in, by the belief; -1: in none, or not known"""
        r = np.linalg.norm(self.est[:3, None, :2] - self.est[None, 3:, :2], axis=2); v = self.var < LOST**2; r[~v[:3]] = r[:, ~v[3:]] = np.inf; r[range(3), range(3)] = np.inf; r[r > self.br] = np.inf
        return np.where(np.isfinite(r).any(1) & (np.arange(3) != self.cling), r.argmin(1), -1)

    def sorted_by(self):
        """for each cube the chance that it lies in its own bin: by the places and their doubts, and by how well the eyes vouch for them since it was let go"""
        D = self.est[:3, :2] - self.est[3:, :2]; d = np.hypot(D[:, 0], D[:, 1]); n = D / np.maximum(d, 1e-6)[:, None]; i, j = 3 * np.arange(3), 9 + 3 * np.arange(3); H = np.zeros((3, N)); r = np.arange(3)
        for k in (0, 1): H[r, i + k] = n[:, k]; H[r, j + k] = -n[:, k]
        v = np.einsum("ij,jk,ik->i", H, self.P, H); m = (self.br - .35 * self.half - d) / np.sqrt(np.maximum(v, 0) + .002**2); t = np.logaddexp(0, -self.trust.sum(1)) + np.logaddexp(0, self.rival) + 1.5 * np.maximum(-self.trust[:, 3] - .3, 0); return self.inside() / (1 + np.exp(-np.clip(1.6 * m, -30, 30))) * np.exp(-t[:3] - t[3:])          # both must be where they are believed to be

    def obs(self, T, q, told, low, last, refused=0., speed=0.):
        """what the hand is told. q: five measured joints and the opening; told: the same as commanded; low: lowest finger corner; last: the last action; refused: share of the last motion the guard did not allow;
        speed: how much faster than 15 degrees a second the joints may turn (1 = twice)"""
        x, R, tz = self.x, self.R, self.tz; g = self.tip(self.half[T]); hy = np.arctan2(R[1, 0], R[0, 0]); az = q[0]; sd = np.sqrt(self.var) / .01; age = np.minimum(self.age, 25) / 10; E = self.est.copy(); E[3:, 2] += self.bh; V = np.clip((E - g) @ R / .1, -4, 4); z = (self.est[:, 2] - tz) / .05; near = np.linalg.norm(self.est[:3, :2] - self.est[3:, :2], axis=1); w = 4 * (self.yaw[T] - hy)
        def cube(i): return [*V[i], min(max(z[i] - self.half[i] / .05, -1), 4), self.half[i] / .02 - 1, sd[i], age[i]]
        def box(i): return [*V[3 + i], min(max(z[3 + i], -1), 4), self.br[i] / .05 - 1, self.bh[i] / .05 - 1, sd[3 + i], age[3 + i], self.sq[i]]
        h = g[:2] - PAN; o = [*(q[:5] - MID), *(8 * (told[:5] - q[:5])), q[5], told[5], 5 * (told[5] - q[5]), float(self.stuck), float(self.cling == T), float(self.cling >= 0 and self.cling != T), (g[2] - tz) / .1, (low - tz) / .05, *R[2], 4 * (h[0] * np.cos(az) - h[1] * np.sin(az)), 4 * (h[0] * np.sin(az) + h[1] * np.cos(az)), *last, refused, speed, *cube(T), np.cos(w), np.sin(w), *box(T), near[T] / .1]
        for i in ((T + 1) % 3, (T + 2) % 3): o += [*cube(i), *box(i), float(near[i] < self.br[i])]
        return np.asarray(o, np.float32)
