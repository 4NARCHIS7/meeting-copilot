"""The public web demo (``MC_MODE=demo``), stage 5.

* ``sandbox`` - anonymous visitors: a signed cookie, a private workspace per visitor and
  the sweeper that deletes sandboxes a day later;
* ``limits``  - per-IP rate limits, open-stream caps and daily question quotas;
* ``cache``   - answers to the example questions and rolling summaries of the archive,
  computed once and then served at zero cost;
* ``seed``    - ``mc seed-demo``: load the demo archive and fill the cache.
"""
