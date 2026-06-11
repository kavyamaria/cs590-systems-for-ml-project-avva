"""
Docker-based sandbox for executing PoC exploit scripts in isolation.

Each call to run_in_sandbox():
  1. Starts an ephemeral container from the configured base image
  2. Installs the vulnerable package version via pip
  3. Optionally installs git and clones the target repository
  4. Injects the PoC script via the Docker archive API (no bind mounts)
  5. Executes the script with a hard timeout
  6. Captures stdout, stderr, and exit code
  7. Destroys the container unconditionally

The container is always removed in the finally block, even on error or timeout.
Network access is left enabled during provisioning (pip needs it) but can be
restricted for pure-library CVEs by setting config.network_disabled=True.
"""

import concurrent.futures
import io
import os
import tarfile
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING

import docker
import docker.errors
from docker.models.containers import Container

if TYPE_CHECKING:
    from avva.telemetry import Telemetry


SUCCESS_MARKER = "VULNERABILITY TRIGGERED"
ARTIFACT_MARKER = "AVVA_ARTIFACT:"


class SandboxSetupError(Exception):
    """Raised when container provisioning fails before the PoC can run."""


class _SandboxComplete(Exception):
    """Internal control flow for precheck results that should still emit telemetry."""

    def __init__(self, result: "SandboxResult") -> None:
        self.result = result


@dataclass
class SandboxConfig:
    """All inputs needed to provision and run one exploit attempt."""

    # pip install specification for the vulnerable package, e.g. "gitpython<3.1.32"
    # Constructed from benchmark.json: f"{entry['package']}{entry['vulnerable_version']}"
    package_spec: str

    # Python source code of the PoC script. Written to /poc.py inside the container.
    poc_script: str

    # PyPI package name. Used only for post-install evidence such as `pip show`.
    package_name: str = ""

    # Python module to import for smoke checks and introspection. Defaults from
    # package_name when omitted.
    import_name: str = ""

    # If set, the repository is cloned to /repo before execution.
    # Only needed for CVEs where the PoC interacts with source files rather than
    # the installed package API.
    repo_url: str = ""

    # Install the git CLI without cloning a repository. Needed for GitPython PoCs
    # that exercise local git commands against attacker-controlled URLs.
    requires_git: bool = False

    # Hard wall-clock limit on the PoC execution step (not provisioning).
    timeout_s: int = int(os.getenv("AVVA_SANDBOX_TIMEOUT", "60"))

    # Hard wall-clock limit on each provisioning command (pip, apt, git clone).
    provisioning_timeout_s: int = int(os.getenv("AVVA_SANDBOX_PROVISION_TIMEOUT", "180"))

    # Docker image to use. Must have Python + pip. git is installed on demand.
    image: str = os.getenv("AVVA_SANDBOX_IMAGE", "python:3.11-slim")


@dataclass
class SandboxResult:
    """Output of one sandbox execution."""

    exit_code: int
    stdout: str
    stderr: str
    timed_out: bool
    provisioning_time_ms: float   # pull image + install deps + inject script
    execution_time_ms: float      # PoC script execution only

    # Non-empty if the container failed to provision (pip error, clone error, etc.)
    # When set, exit_code is -1 and execution_time_ms is 0.
    setup_error: str = ""

    # Evidence captured from the sandbox for downstream audit/reporting.
    package_info: str = ""
    validation_artifact: str = ""
    import_info: str = ""
    introspection_info: str = ""

    # Structured progress feedback for reflection. Scores are monotonic stages:
    # 0 syntax failed, 1 package/import failed, 2 exploit ran but failed,
    # 3 exploit exited cleanly without marker, 4 vulnerable success before/with
    # failed differential validation, 5 vulnerable success and patched failure.
    failure_stage: str = ""
    progress_score: int = 0
    feedback_summary: str = ""

    # Differential validation compares this PoC against the patched package.
    # A real vulnerability reproduction should succeed only on the vulnerable
    # package and fail on the patched package.
    differential_checked: bool = False
    differential_passed: bool = False
    differential_error: str = ""
    patched_package_spec: str = ""
    patched_result: "SandboxResult | None" = None
    duplicate_of_iteration: int | None = None

    @property
    def success_marker_present(self) -> bool:
        """True when stdout contains the exact success marker required of PoCs."""
        return SUCCESS_MARKER in self.stdout

    @property
    def poc_succeeded(self) -> bool:
        """True only when the PoC exits cleanly and prints the required success marker."""
        return (
            self.exit_code == 0
            and not self.timed_out
            and not self.setup_error
            and self.success_marker_present
        )

    @property
    def succeeded(self) -> bool:
        """True when the PoC succeeds and differential validation does not reject it."""
        if not self.poc_succeeded:
            return False
        if self.differential_checked:
            return self.differential_passed
        return True


def config_from_benchmark_entry(entry: dict, poc_script: str) -> SandboxConfig:
    """Build a SandboxConfig from a benchmark.json entry dict and a generated PoC."""
    repo_url = entry.get("repo_url", "") if entry.get("requires_repo_clone", False) else ""
    return SandboxConfig(
        package_spec=f"{entry['package']}{entry['vulnerable_version']}",
        package_name=entry.get("package", ""),
        import_name=entry.get("import_name", ""),
        poc_script=poc_script,
        repo_url=repo_url,
        requires_git=entry.get("requires_git", False),
        image=entry.get("sandbox_image")
        or os.getenv("AVVA_SANDBOX_IMAGE", "python:3.11-slim"),
    )


# ── Internal helpers ──────────────────────────────────────────────────────────

def _docker_client() -> docker.DockerClient:
    docker_host = os.getenv("DOCKER_HOST")
    if docker_host:
        return docker.DockerClient(base_url=docker_host)
    return docker.from_env()


def _make_tar(filename: str, content: bytes) -> io.BytesIO:
    """Pack a single file into an in-memory tar archive for container.put_archive()."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tar:
        info = tarfile.TarInfo(name=filename)
        info.size = len(content)
        info.mode = 0o644
        tar.addfile(info, io.BytesIO(content))
    buf.seek(0)
    return buf


def _exec_capture_with_timeout(
    container: Container,
    cmd: list[str],
    timeout_s: int,
) -> tuple[int, str, str, bool]:
    """
    Run a command inside the container with a wall-clock timeout.

    Docker's exec_run() is blocking and has no native timeout. Avoid using a
    ThreadPoolExecutor context manager here: it waits for the worker during
    __exit__, which would turn a timeout back into an indefinite hang.
    """
    def _run() -> tuple[int, bytes, bytes]:
        result = container.exec_run(cmd, demux=True)
        stdout_b, stderr_b = result.output or (b"", b"")
        return result.exit_code, stdout_b or b"", stderr_b or b""

    pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    future = pool.submit(_run)
    try:
        exit_code, stdout_b, stderr_b = future.result(timeout=timeout_s)
        return (
            exit_code,
            stdout_b.decode(errors="replace"),
            stderr_b.decode(errors="replace"),
            False,
        )
    except concurrent.futures.TimeoutError:
        future.cancel()
        return -1, "", f"Command timed out after {timeout_s}s: {cmd!r}", True
    finally:
        pool.shutdown(wait=False, cancel_futures=True)


def _exec_checked(container: Container, cmd: list[str], timeout_s: int) -> None:
    """
    Run a command inside the container and raise SandboxSetupError if it fails.
    Used during the provisioning phase where any failure is unrecoverable.
    """
    exit_code, _stdout, stderr, timed_out = _exec_capture_with_timeout(
        container, cmd, timeout_s
    )
    if timed_out:
        raise SandboxSetupError(stderr)
    if exit_code != 0:
        raise SandboxSetupError(
            f"Setup command {cmd!r} exited {exit_code}.\n"
            f"stderr: {stderr}"
        )


def _exec_capture(
    container: Container,
    cmd: list[str],
    timeout_s: int,
) -> tuple[int, str, str]:
    """Run a command and return decoded exit code, stdout, and stderr."""
    exit_code, stdout, stderr, _timed_out = _exec_capture_with_timeout(
        container, cmd, timeout_s
    )
    return exit_code, stdout, stderr


def _extract_validation_artifact(stdout: str) -> str:
    """Extract explicit validation artifact lines printed by the PoC."""
    artifacts = [
        line.strip()
        for line in stdout.splitlines()
        if line.strip().startswith(ARTIFACT_MARKER)
    ]
    return "\n".join(artifacts)


def _default_import_name(config: SandboxConfig) -> str:
    if config.import_name:
        return config.import_name
    if config.package_name:
        return config.package_name.replace("-", "_").lower()
    package = config.package_spec.split("<", 1)[0].split("=", 1)[0].split(">", 1)[0]
    return package.replace("-", "_").lower()


def _feedback_from_result(result: SandboxResult) -> str:
    if result.feedback_summary:
        return result.feedback_summary
    if result.setup_error:
        return result.setup_error.splitlines()[0][:500]
    if result.timed_out:
        return result.stderr.splitlines()[0][:500] if result.stderr else "execution timed out"
    if result.stderr:
        return result.stderr.strip().splitlines()[0][:500]
    if result.stdout:
        return result.stdout.strip().splitlines()[0][:500]
    return "no output"


def _classify_execution_result(result: SandboxResult) -> SandboxResult:
    if result.timed_out:
        result.failure_stage = "exploit_run"
        result.progress_score = max(result.progress_score, 2)
        result.feedback_summary = "PoC execution timed out."
    elif result.poc_succeeded:
        result.failure_stage = ""
        result.progress_score = max(result.progress_score, 4)
        result.feedback_summary = "PoC reached the vulnerable success marker."
    elif result.exit_code == 0:
        result.failure_stage = "exploit_run"
        result.progress_score = max(result.progress_score, 3)
        result.feedback_summary = (
            "PoC exited cleanly but did not print the required success marker."
        )
    else:
        result.failure_stage = "exploit_run"
        result.progress_score = max(result.progress_score, 2)
        result.feedback_summary = _feedback_from_result(result)
    return result


def _run_import_check(
    container: Container,
    import_name: str,
    timeout_s: int,
) -> tuple[int, str, str, bool]:
    script = (
        "import importlib, sys\n"
        f"module_name = {import_name!r}\n"
        "try:\n"
        "    module = importlib.import_module(module_name)\n"
        "    version = getattr(module, '__version__', 'unknown')\n"
        "    print(f'imported {module_name} version={version}')\n"
        "except Exception as exc:\n"
        "    print(f'{type(exc).__name__}: {exc}', file=sys.stderr)\n"
        "    sys.exit(1)\n"
    )
    return _exec_capture_with_timeout(container, ["python", "-c", script], timeout_s)


def _collect_introspection(
    container: Container,
    import_name: str,
    timeout_s: int,
) -> str:
    script = (
        "import importlib, inspect\n"
        f"module_name = {import_name!r}\n"
        "module = importlib.import_module(module_name)\n"
        "version = getattr(module, '__version__', 'unknown')\n"
        "attrs = [a for a in dir(module) if not a.startswith('_')]\n"
        "print(f'module={module_name} version={version}')\n"
        "print('attributes=' + ', '.join(attrs[:120]))\n"
        "for name in attrs[:60]:\n"
        "    obj = getattr(module, name, None)\n"
        "    if callable(obj):\n"
        "        try:\n"
        "            print(f'signature {name}{inspect.signature(obj)}')\n"
        "        except Exception:\n"
        "            pass\n"
    )
    exit_code, stdout, stderr, timed_out = _exec_capture_with_timeout(
        container, ["python", "-c", script], min(timeout_s, 10)
    )
    if timed_out:
        return "introspection timed out"
    if exit_code != 0:
        return stderr.strip()[:4000]
    return stdout.strip()[:4000]


def _exec_with_timeout(
    container: Container, timeout_s: int
) -> tuple[int, str, str, bool]:
    """
    Run /poc.py inside the container with a hard timeout.

    Returns (exit_code, stdout, stderr, timed_out).
    Uses a background thread so the main thread can enforce the timeout;
    the container is destroyed by the caller regardless of outcome.
    """
    def _run() -> tuple[int, bytes, bytes]:
        result = container.exec_run(["python", "/poc.py"], demux=True)
        stdout_b, stderr_b = result.output or (b"", b"")
        return result.exit_code, stdout_b or b"", stderr_b or b""

    pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    future = pool.submit(_run)
    try:
        exit_code, stdout_b, stderr_b = future.result(timeout=timeout_s)
        return (
            exit_code,
            stdout_b.decode(errors="replace"),
            stderr_b.decode(errors="replace"),
            False,
        )
    except concurrent.futures.TimeoutError:
        future.cancel()
        return -1, "", f"Execution timed out after {timeout_s}s", True
    finally:
        pool.shutdown(wait=False, cancel_futures=True)


# ── Public API ────────────────────────────────────────────────────────────────

def run_in_sandbox(
    config: SandboxConfig,
    telemetry: "Telemetry | None" = None,
    cve_id: str = "",
    iteration: int = 0,
    poc_script: str = "",
) -> SandboxResult:
    """
    Execute a PoC script in an isolated Docker container.

    The container is destroyed unconditionally in the finally block.
    Provisioning errors (pip failure, clone failure) are surfaced via
    SandboxResult.setup_error rather than raising, so the agent can
    treat them as a failed attempt and reflect.
    """
    client = _docker_client()
    container: Container | None = None
    t_provision_start = time.monotonic()
    package_info = ""
    import_info = ""
    introspection_info = ""
    import_name = _default_import_name(config)
    provision_emitted = False

    try:
        container = client.containers.run(
            image=config.image,
            command=["sleep", "infinity"],
            detach=True,
            mem_limit="512m",
            network_mode="bridge",   # required for pip install
            # No privileged mode; no host mounts
        )

        # Inject and syntax-check the PoC before spending time on pip install.
        container.put_archive("/", _make_tar("poc.py", config.poc_script.encode()))
        t_exec_start = time.monotonic()
        exit_code, stdout, stderr, timed_out = _exec_capture_with_timeout(
            container,
            ["python", "-m", "py_compile", "/poc.py"],
            min(config.timeout_s, 20),
        )
        syntax_ms = (time.monotonic() - t_exec_start) * 1000
        if timed_out or exit_code != 0:
            provisioning_ms = (time.monotonic() - t_provision_start) * 1000
            result = SandboxResult(
                exit_code=exit_code,
                stdout=stdout,
                stderr=stderr,
                timed_out=timed_out,
                provisioning_time_ms=round(provisioning_ms, 1),
                execution_time_ms=round(syntax_ms, 1),
                failure_stage="syntax_check",
                progress_score=0,
                feedback_summary="Python syntax check failed before package install.",
            )
            raise _SandboxComplete(result)

        # Install system git before import checks for packages such as GitPython,
        # which initialize against the git executable during import.
        if config.requires_git or config.repo_url:
            _exec_checked(
                container,
                ["apt-get", "update", "-qq"],
                config.provisioning_timeout_s,
            )
            _exec_checked(
                container,
                ["apt-get", "install", "-y", "--no-install-recommends", "-qq", "git"],
                config.provisioning_timeout_s,
            )

        # Install the vulnerable package
        _exec_checked(
            container,
            ["pip", "install", "--quiet", "--no-cache-dir", config.package_spec],
            config.provisioning_timeout_s,
        )

        if config.package_name:
            _, package_stdout, package_stderr = _exec_capture(
                container,
                ["python", "-m", "pip", "show", config.package_name],
                config.provisioning_timeout_s,
            )
            package_info = (package_stdout or package_stderr).strip()

        t_exec_start = time.monotonic()
        exit_code, import_stdout, import_stderr, timed_out = _run_import_check(
            container,
            import_name,
            config.timeout_s,
        )
        import_ms = (time.monotonic() - t_exec_start) * 1000
        import_info = (import_stdout or import_stderr).strip()
        if timed_out or exit_code != 0:
            provisioning_ms = (time.monotonic() - t_provision_start) * 1000
            result = SandboxResult(
                exit_code=exit_code,
                stdout=import_stdout,
                stderr=import_stderr,
                timed_out=timed_out,
                provisioning_time_ms=round(provisioning_ms, 1),
                execution_time_ms=round(import_ms, 1),
                package_info=package_info,
                import_info=import_info,
                failure_stage="import_check",
                progress_score=1,
                feedback_summary=f"Target module import failed: {import_info}",
            )
            raise _SandboxComplete(result)

        introspection_info = _collect_introspection(
            container,
            import_name,
            config.provisioning_timeout_s,
        )

        # Clone repo only when the PoC needs source access.
        if config.repo_url:
            _exec_checked(
                container,
                ["git", "clone", "--depth", "1", "--quiet", config.repo_url, "/repo"],
                config.provisioning_timeout_s,
            )

        provisioning_ms = (time.monotonic() - t_provision_start) * 1000

        if telemetry:
            telemetry.emit(
                "sandbox_provision_complete",
                cve_id=cve_id,
                iteration=iteration,
                provisioning_ms=round(provisioning_ms, 1),
            )
            provision_emitted = True

        # Execute
        t_exec_start = time.monotonic()
        exit_code, stdout, stderr, timed_out = _exec_with_timeout(
            container, config.timeout_s
        )
        execution_ms = (time.monotonic() - t_exec_start) * 1000

        result = SandboxResult(
            exit_code=exit_code,
            stdout=stdout,
            stderr=stderr,
            timed_out=timed_out,
            provisioning_time_ms=round(provisioning_ms, 1),
            execution_time_ms=round(execution_ms, 1),
            package_info=package_info,
            import_info=import_info,
            introspection_info=introspection_info,
            validation_artifact=_extract_validation_artifact(stdout),
            progress_score=2,
        )
        result = _classify_execution_result(result)

    except _SandboxComplete as complete:
        result = complete.result

    except SandboxSetupError as exc:
        provisioning_ms = (time.monotonic() - t_provision_start) * 1000
        result = SandboxResult(
            exit_code=-1,
            stdout="",
            stderr="",
            timed_out=False,
            provisioning_time_ms=round(provisioning_ms, 1),
            execution_time_ms=0.0,
            setup_error=str(exc),
            package_info=package_info,
            import_info=import_info,
            introspection_info=introspection_info,
            failure_stage="provision",
            progress_score=1 if import_info else 0,
            feedback_summary=str(exc).splitlines()[0][:500],
        )

    except docker.errors.DockerException as exc:
        provisioning_ms = (time.monotonic() - t_provision_start) * 1000
        result = SandboxResult(
            exit_code=-1,
            stdout="",
            stderr="",
            timed_out=False,
            provisioning_time_ms=round(provisioning_ms, 1),
            execution_time_ms=0.0,
            setup_error=f"Docker error: {exc}",
            package_info=package_info,
            import_info=import_info,
            introspection_info=introspection_info,
            failure_stage="provision",
            progress_score=0,
            feedback_summary=f"Docker error: {exc}",
        )

    finally:
        if container is not None:
            try:
                container.remove(force=True)
            except docker.errors.DockerException:
                pass
        client.close()

    if telemetry:
        if not provision_emitted:
            telemetry.emit(
                "sandbox_provision_complete",
                cve_id=cve_id,
                iteration=iteration,
                provisioning_ms=round(result.provisioning_time_ms, 1),
            )
        telemetry.emit(
            "sandbox_exec_complete",
            cve_id=cve_id,
            iteration=iteration,
            exit_code=result.exit_code,
            timed_out=result.timed_out,
            execution_ms=round(result.execution_time_ms, 1),
            setup_error=result.setup_error or None,
            success_marker_present=result.success_marker_present,
            poc_succeeded=result.poc_succeeded,
            sandbox_succeeded=result.succeeded,
            validation_artifact=result.validation_artifact or None,
            package_name=config.package_name or None,
            import_name=import_name or None,
            sandbox_image=config.image or None,
            package_spec=config.package_spec,
            package_info=result.package_info or None,
            import_info=result.import_info or None,
            introspection_info=result.introspection_info or None,
            failure_stage=result.failure_stage or None,
            progress_score=result.progress_score,
            feedback_summary=result.feedback_summary or None,
            differential_checked=result.differential_checked,
            differential_passed=result.differential_passed,
            differential_error=result.differential_error or None,
            patched_package_spec=result.patched_package_spec or None,
            stdout=result.stdout if result.stdout else None,
            stderr=result.stderr if result.stderr else None,
            poc_script=poc_script if poc_script else None,
        )

    return result
