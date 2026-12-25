"""Side-effect imports: each submodule registers its engine on import."""
from . import wav2lip  # noqa: F401
from . import sadtalker  # noqa: F401
from . import wav2lip_fast  # noqa: F401  (D-018: persistent Wav2Lip)
from . import musetalk  # noqa: F401      (D-018: MuseTalk worker)
