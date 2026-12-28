"""The new pipeline: sees all the time, predicts, and plans again while the arm moves. Goals: GOAL.md; the world it is tested in: world.py."""
GAMMA = .99                 # how much a decision (0.2 s) later counts less: five seconds more cost a fifth. With .98 they cost two fifths, and a hand that learns with that would rather risk a cube than take its time
