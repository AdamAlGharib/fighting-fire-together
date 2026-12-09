QMIX learning-signal options removed after testing (2026-12-02): n_step (n-step returns: n=5 -29, n=10 -43
points on three fires vs qmix, 0/5 seeds), shaping_scale (0.1 x shaping in the team reward: -16, 0/5),
double_q (double-Q targets: +2, no effect). See report notes 4.20.
Code: qmix-learning-signal.patch applies on top of commit 199bd7d (it also contains the recurrent learner,
kept in the repository). Outputs: runs/ and logs/ (core-realistic arms qmix_nstep5, qmix_nstep10,
qmix_shaping, qmix_double; 5 seeds each).
