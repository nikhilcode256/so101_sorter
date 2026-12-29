"""What to do next, decided anew every fifth of a second from the belief alone: sort, look for something, or make sure that the work is done.

There is no order of steps and no memory of a plan, only how long it has been looking. The same code decides on the robot, in live/world.py and in the practice world."""
import numpy as np

from live.belief import LOST
from live.look import Look

LOOKS = 40                                                # decisions it may spend on making sure that all is sorted, in one go
AGAIN = 2                                                 # times a cube is looked for once more because the second opinion does not see it in its bin, or because it is not sure enough that it is there
SURELY = .8                                               # below this chance for any cube the work does not count as done
WAIT = 20                                                 # decisions it waits at the end for the second opinion
SETTLE = 15                                               # decisions it waits, out of the way, until the slow eye has measured a cube twice at the same height, before it goes for that cube
SEARCH = 50                                               # and on looking for something, before it tries for as long with what it has
NAME = ("red cube", "green cube", "blue cube")
UP = np.array([0., -.6, 0, 0, 0, 1.])


class Mind:
    def __init__(self, plan, look=None, order=None):
        """order: live/order.py's Choice, which says what cube goes where next; None: the rules below do, and every cube goes to its own bin"""
        self.order = order; self.plan, self.look = plan, look or Look(); self.rest = self.looked = self.sought = 0; self.sent = np.zeros(3, int); self.waited = 0; self.calm = np.zeros(3, int)

    def next(self, S, m, told, b, vmax):
        """S: Belief.state(); m, told: joints and opening, measured and commanded; b: the belief; vmax: rad/s -> motion, record, whether the work is done (True, or in words why it stops without being sure)"""
        ins = b.inside(); left = [i for i in range(3) if not ins[i]]
        if not left:                                                         # by all it knows everything is sorted. Does it look like that too?
            a, rec = self.look.choose(m, told, b, vmax) if self.looked < LOOKS else (None, dict(T=None)); self.looked += a is not None
            weak = b.sorted_by() < SURELY
            if a is None and (no := [i for i in range(3) if (b.denied()[i] or b.denied()[3 + i] or weak[i]) and self.sent[i] < AGAIN]):          # the second opinion still says no, or it is not sure itself: then it is not done, that cube is looked for
                for i in no: b.doubt(i); self.sent[i] += 1
                self.looked = 0; return UP.copy(), dict(rec, left=no, denied=no), False
            if a is None and b.heard is not None and not b.heard[:3].all() and self.waited < WAIT: self.waited += 1; return UP.copy(), dict(rec, left=left, waits=True), False          # the second opinion comes late: about the last cube it has not said anything yet
            self.rest += a is None; return UP.copy() if a is None else a, dict(rec, left=left), self.rest >= 3 and ("not sure that it is in its bin: " + ", ".join(NAME[i] for i in range(3) if weak[i]) if weak.any() else True)
        self.rest = self.looked = self.waited = 0; a = None; v = b.var > LOST**2; mine = [b.cling] if b.cling in left else left; ready = [i for i in mine if not v[i] and not v[3 + i]]          # known are the cube and its bin
        if self.order is not None and (g := self.order.next(S, b, self.plan)) is not None:          # the whole table can be put into words: cube and place are worked out
            i, to, why = g; self.sought = 0
            if b.cling < 0 and b.heard is not None and (b.solid[i] is None or b.solid[i][1] < 2) and self.calm[i] < SETTLE: self.calm[i] += 1; return UP.copy(), dict(T=None, left=left, measures=[i], order=why), False
            if b.cling >= 0: self.calm[b.cling] = 0
            a, rec = self.plan.choose(S, [i], to); return a, dict(rec, left=left, order=why), False
        if len(ready) > 1 and not b.denied()[ready].all(): ready = [i for i in ready if not b.denied()[i]]          # what two opinions agree on comes first
        if b.cling < 0: w = b.astray(); ready = [i for i in ready if w[i] in left] or ready          # a bin that is still needed holds another cube: that one comes out first
        if b.cling < 0: w = b.loaded(); ready = [i for i in ready if not w[i]] or ready          # what lies on top comes first
        else: self.calm[b.cling] = 0
        if ready and b.cling < 0 and b.heard is not None:                    # it takes the time to look properly: a cube of which it is known for sure where and how high it is comes first; if there is none, it waits for that
            sure = [i for i in ready if b.solid[i] is not None and b.solid[i][1] > 1]; wait = [i for i in ready if i not in sure and self.calm[i] < SETTLE]
            if not sure and wait: self.calm[wait] += 1; self.sought = 0; return UP.copy(), dict(T=None, left=left, measures=wait), False
            ready = sure or ready
        if ready: self.sought = 0
        else:
            self.sought += 1
            if self.sought % (2 * SEARCH) < SEARCH: a, rec = self.look.find(m, told, b, vmax, sorted({k for i in mine for k in (i, 3 + i) if v[k]}))
        if a is None: a, rec = self.plan.choose(S, ready or mine)
        return a, dict(rec, left=left), False
