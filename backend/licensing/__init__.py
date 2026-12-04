"""Anvil-LLM licensing: offline Ed25519 licence keys, machine code, deregistration, and the one feature gate.

Public surface (everything else in the app should only use these):

* ``feature_allowed(name)`` / ``require_feature(name)``  - the single Free/Pro gate (backend)
* ``license_payload()``                                   - what ``GET /api/license`` returns (frontend gate)
* ``licence_status()`` / ``activate_key()`` / ``remove_key()`` / ``deregister_machine()`` / ``machine_code()``
"""

from backend.licensing import gate  # noqa: F401
from backend.licensing.gate import (  # noqa: F401
    FEATURES,
    effective_tier,
    feature_allowed,
    features_map,
    license_payload,
    require_feature,
)
from backend.licensing.keys import (  # noqa: F401
    LicenceError,
    machine_code,
    verify_key,
)
from backend.licensing.store import (  # noqa: F401
    activate_key,
    deregister_machine,
    licence_status,
    remove_key,
)
