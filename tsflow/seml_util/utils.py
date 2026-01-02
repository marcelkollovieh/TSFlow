import os
from pathlib import Path

from aim.pytorch_lightning import AimLogger
from seml.database import get_collection

from tsflow.seml_util.logger import SemlLogger


def create_logdir(logdir, ex):
    """Create log directory with cross-platform compatibility.

    Works both in SLURM HPC environments and local environments (Windows/macOS/Linux).
    If SLURM environment variables are not available, falls back to local mode.
    """
    _id = ex.current_run.config["overwrite"]
    db_collection = get_collection(ex.current_run.config["db_collection"])
    name = db_collection.find_one({"_id": _id})["seml"]["name"]

    # Try to get SLURM environment variables (HPC cluster mode)
    # If not available, use local mode (works on Windows/macOS/Linux)
    array_job_id = os.environ.get("SLURM_ARRAY_JOB_ID")
    array_task_id = ex.current_run._id

    if array_job_id is None:
        # Local/non-SLURM mode: compatible with all platforms
        array_job_id = "local"
        array_task_id = ex.current_run._id

    # Use os.path.join for cross-platform path handling
    logdir = os.path.join(logdir, f"{name}_{array_job_id}_{array_task_id}")
    logdir = os.path.abspath(logdir)

    # pathlib.Path works consistently across Windows/macOS/Linux
    Path(logdir).mkdir(parents=True, exist_ok=True)
    return logdir, array_job_id, array_task_id


def get_loggers(ex, run_name, logdir, hparams, media_logger):
    seml_logger = SemlLogger(ex, logdir, media_logger)
    aim_logger = AimLogger(run_name=run_name)
    aim_logger.log_hyperparams(hparams)
    return [aim_logger, seml_logger]
