"""joga-play — mjlab's ``play`` with a Record button in the viser viewer.

Same arguments as ``play``, except that ``--viewer auto`` means viser. Clips go
to ``videos/`` next to ``--checkpoint-file``, else to ``videos/<task>/``.

    uv run joga-play Joga-Match --num-envs 1 --checkpoint-file <run>/model_9500.pt
"""

from __future__ import annotations

from dataclasses import replace
from functools import partial
from pathlib import Path

__all__ = ["main"]


def main() -> None:
    from mjlab.scripts import play

    from joga.core.viewer import RecordingViserPlayViewer

    run_play = play.run_play

    def run_recordable(task_id: str, cfg: play.PlayConfig) -> None:
        video_dir = (Path(cfg.checkpoint_file).parent / "videos" if cfg.checkpoint_file
                     else Path("videos") / task_id)
        play.ViserPlayViewer = partial(RecordingViserPlayViewer, video_dir=video_dir)
        run_play(task_id, replace(cfg, viewer="viser") if cfg.viewer == "auto" else cfg)

    play.run_play = run_recordable
    play.main()


if __name__ == "__main__":
    main()
