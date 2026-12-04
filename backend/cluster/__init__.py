"""Stage 4c-5: Cluster Control (multi-node Anvil-LLM).

One Anvil-LLM dashboard is the *master*. Other machines run the light ``anvil-worker``
agent (``backend/cluster/agent.py``, stdlib only), which joins with a token, runs llama.cpp's
``rpc-server`` and reports telemetry. The master can then:

* list workers with health + telemetry (Cluster tab),
* start a llama-server that splits a model across workers with ``--rpc host:port,...``,
* route /v1 requests to OpenAI-compatible endpoints a worker advertises,
* recover when a worker goes down (drop it and restart, or stop and fail over).

PRO-CANDIDATE: Cluster Control is planned as a Pro feature (1 Pro key = 1 master, unlimited
workers). It is deliberately NOT gated yet; licensing is wired in separately.
"""
