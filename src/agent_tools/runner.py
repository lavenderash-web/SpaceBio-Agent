from __future__ import annotations

import ctypes
import errno
import hashlib
import json
import os
import platform
import socket
import subprocess
import tempfile
import sys
import fcntl
import time
import re
import threading
import signal
from importlib.metadata import version
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
STATE_DIR = Path.home() / ".sci" / "state" / "spacebio_tools"
LOG_PATH = STATE_DIR / "runtime_log.jsonl"
REGISTRY_PATH = Path(__file__).resolve().parent / "registry.json"
PINNED_REGISTRY_SHA256 = "b9f3610a8295bcb865942cceda28dc4b04c21812760a9a4a1017eac1cce58739"
SCRATCH_DIR = Path.home() / ".sci" / "cache" / "scratch"

PYTHON_PATH = Path("/home/codespace/.python/current/bin/python3").resolve()
EXPECTED_PYTHON = "3.14.2"
EXPECTED_ABI = 4

EXPECTED_PACKAGES = {
    "pandas": "3.1.2",
    "numpy": "2.5.5",
    "scipy": "1.18.1",
    "scikit-learn": "1.10.0",
    "six": "1.17.0",
    "python-dateutil": "3.0.0",
}

# Linux x86_64 Landlock syscall numbers.
SYS_CREATE_RULESET = 444
SYS_ADD_RULE = 445
SYS_RESTRICT_SELF = 446

LANDLOCK_RULE_PATH_BENEATH = 1

# Filesystem access rights, Landlock ABI 1–3.
FS_EXECUTE = 1 << 0
FS_WRITE_FILE = 1 << 1
FS_READ_FILE = 1 << 2
FS_READ_DIR = 1 << 3
FS_REMOVE_DIR = 1 << 4
FS_REMOVE_FILE = 1 << 5
FS_MAKE_CHAR = 1 << 6
FS_MAKE_DIR = 1 << 7
FS_MAKE_REG = 1 << 8
FS_MAKE_SOCK = 1 << 9
FS_MAKE_FIFO = 1 << 10
FS_MAKE_BLOCK = 1 << 11
FS_MAKE_SYM = 1 << 12
FS_REFER = 1 << 13
FS_TRUNCATE = 1 << 14

FS_READ = FS_READ_FILE | FS_READ_DIR
FS_READ_EXECUTE = FS_READ | FS_EXECUTE
FS_ALL = (1 << 15) - 1

# Landlock ABI 4 network access rights.
NET_BIND_TCP = 1 << 0
NET_CONNECT_TCP = 1 << 1
NET_ALL = NET_BIND_TCP | NET_CONNECT_TCP

libc = ctypes.CDLL(None, use_errno=True)


class RulesetAttr(ctypes.Structure):
    _fields_ = [
        ("handled_access_fs", ctypes.c_uint64),
        ("handled_access_net", ctypes.c_uint64),
    ]


class PathBeneathAttr(ctypes.Structure):
    _fields_ = [
        ("allowed_access", ctypes.c_uint64),
        ("parent_fd", ctypes.c_int32),
        ("reserved", ctypes.c_uint32),
    ]


def _syscall(number: int, *args: object) -> int:
    result = libc.syscall(number, *args)
    if result < 0:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error))
    return result


def landlock_abi() -> int:
    return _syscall(SYS_CREATE_RULESET, 0, 0, 1)


def _add_path_rule(ruleset_fd: int, path: Path, rights: int) -> None:
    flags = os.O_PATH | os.O_CLOEXEC
    fd = os.open(path, flags)
    try:
        rule = PathBeneathAttr(rights, fd, 0)
        _syscall(
            SYS_ADD_RULE,
            ruleset_fd,
            LANDLOCK_RULE_PATH_BENEATH,
            ctypes.byref(rule),
            0,
        )
    finally:
        os.close(fd)


def apply_landlock() -> None:
    if platform.machine() != "x86_64":
        raise RuntimeError("Unsupported architecture")

    abi = landlock_abi()
    if abi != EXPECTED_ABI:
        raise RuntimeError(
            f"Landlock ABI mismatch: expected {EXPECTED_ABI}, found {abi}"
        )


    attr = RulesetAttr(FS_ALL, NET_ALL)
    ruleset_fd = _syscall(
        SYS_CREATE_RULESET,
        ctypes.byref(attr),
        ctypes.sizeof(attr),
        0,
    )

    try:
        # Read/execute locations.
        for path in (Path("/usr"),):
            _add_path_rule(ruleset_fd, path, FS_READ_EXECUTE)

        # Parent directories: traversal/listing only.
        parent_dirs = (
            Path("/workspaces"),
            Path("/home"),
            Path("/home/codespace"),
            Path("/home/codespace/.sci"),
            Path("/home/codespace/.sci/cache"),
        )
        for directory in parent_dirs:
            _add_path_rule(ruleset_fd, directory, FS_READ_DIR)

        # Read-only locations.
        read_dirs = (
            Path("/etc"),
            PROJECT_ROOT,
        )
        for directory in read_dirs:
            _add_path_rule(ruleset_fd, directory.resolve(), FS_READ)

        # Scratch is the only writable location.
        _add_path_rule(ruleset_fd, SCRATCH_DIR.resolve(), FS_ALL)

        # No network rules are added: bind/connect are denied.
        _syscall(157, 38, 1, 0, 0, 0)  # prctl(PR_SET_NO_NEW_PRIVS, 1)

        _syscall(SYS_RESTRICT_SELF, ruleset_fd, 0)
    finally:
        os.close(ruleset_fd)



def validate_registry(
    registry_path: Path = REGISTRY_PATH,
    pinned_hash: str = PINNED_REGISTRY_SHA256,
    environment: dict | None = None,
) -> dict:
    """Validate trusted registry bytes and current enforcement prerequisites."""
    errors = []

    try:
        raw = registry_path.read_bytes()
    except OSError as exc:
        return {
            "ok": False,
            "status": "config_error",
            "errors": [f"Registry unreadable: {exc}"],
        }

    actual_hash = hashlib.sha256(raw).hexdigest()
    if actual_hash != pinned_hash:
        errors.append("Registry SHA-256 mismatch")

    try:
        registry = json.loads(raw)
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        registry = None
        errors.append(f"Invalid registry JSON: {exc}")

    if isinstance(registry, dict):
        if registry.get("schema_version") != 1:
            errors.append("Unsupported registry schema")

        enforcement = registry.get("enforcement")
        if not isinstance(enforcement, dict):
            errors.append("Missing enforcement configuration")
        else:
            if enforcement.get("required") is not True:
                errors.append("Landlock enforcement is not required")
            if enforcement.get("backend") != "landlock":
                errors.append("Unsupported enforcement backend")
            if enforcement.get("abi") != EXPECTED_ABI:
                errors.append("Registry Landlock ABI mismatch")

        if not isinstance(registry.get("tools"), dict):
            errors.append("Invalid tools registry")

    elif registry is not None:
        errors.append("Registry root must be an object")

    if not isinstance(environment, dict):
        errors.append("Environment healthcheck was not supplied or is invalid")
    else:
        if environment.get("ok") is not True:
            errors.append("Environment healthcheck failed")
        if environment.get("landlock_abi") != EXPECTED_ABI:
            errors.append("Environment Landlock ABI mismatch")
        if environment.get("python_version") != EXPECTED_PYTHON:
            errors.append("Environment Python version mismatch")
        if environment.get("architecture") != "x86_64":
            errors.append("Environment architecture mismatch")

    return {
        "ok": not errors,
        "status": "valid" if not errors else "config_error",
        "registry_sha256": actual_hash,
        "registry": registry if not errors else None,
        "errors": errors,
    }

def authorize_tool_entry(
    tool_name: str,
    registry: dict,
    project_root: Path = PROJECT_ROOT,
) -> dict:
    """Authorize a registered tool without executing it."""
    if not isinstance(tool_name, str) or not re.fullmatch(
        r"spacebio_[a-z0-9_]{1,64}", tool_name
    ):
        return {
            "ok": False,
            "status": "authorization_denied",
            "reason": "Invalid tool name",
        }

    if not isinstance(registry, dict):
        return {
            "ok": False,
            "status": "config_error",
            "reason": "Invalid registry object",
        }

    tools = registry.get("tools")
    if not isinstance(tools, dict):
        return {
            "ok": False,
            "status": "config_error",
            "reason": "Invalid tools registry",
        }

    entry = tools.get(tool_name)
    if not isinstance(entry, dict):
        return {
            "ok": False,
            "status": "authorization_denied",
            "reason": "Tool is not registered",
        }

    if entry.get("enabled") is not True:
        return {
            "ok": False,
            "status": "authorization_denied",
            "reason": "Tool is disabled",
        }

    relative_script = entry.get("script")
    expected_hash = entry.get("sha256")
    timeout = entry.get("timeout_seconds")

    if (
        not isinstance(relative_script, str)
        or not relative_script
        or not isinstance(expected_hash, str)
        or not re.fullmatch(r"[a-f0-9]{64}", expected_hash)
        or type(timeout) is not int
        or not 1 <= timeout <= 900
    ):
        return {
            "ok": False,
            "status": "config_error",
            "reason": "Invalid tool configuration",
        }

    root = project_root.resolve()

    try:
        script_path = (root / relative_script).resolve(strict=True)
        script_path.relative_to(root)
    except (OSError, ValueError):
        return {
            "ok": False,
            "status": "authorization_denied",
            "reason": "Script path is missing or outside project root",
        }

    if not script_path.is_file() or script_path.suffix != ".py":
        return {
            "ok": False,
            "status": "authorization_denied",
            "reason": "Registered script is not a Python file",
        }

    try:
        actual_hash = hashlib.sha256(script_path.read_bytes()).hexdigest()
    except OSError as exc:
        return {
            "ok": False,
            "status": "authorization_denied",
            "reason": f"Cannot read registered script: {exc}",
        }
    if actual_hash != expected_hash:
        return {
            "ok": False,
            "status": "authorization_denied",
            "reason": "Script SHA-256 mismatch",
        }

    return {
        "ok": True,
        "status": "authorized",
        "tool_name": tool_name,
        "script_path": str(script_path),
        "timeout_seconds": timeout,
        "script_sha256": actual_hash,
    }
def append_runtime_log(
    event: str,
    tool_name: str,
    status: str,
    duration_ms: int,
    log_path: Path = LOG_PATH,
    max_bytes: int = 1_048_576,
) -> None:
    """Append one bounded operational event with concurrent-writer locking."""
    if not all(isinstance(value, str) and value for value in (
        event, tool_name, status
    )):
        raise ValueError("Log event fields must be non-empty strings")

    if not isinstance(duration_ms, int) or duration_ms < 0:
        raise ValueError("duration_ms must be a non-negative integer")

    if max_bytes <= 0:
        raise ValueError("max_bytes must be positive")

    record = {
        "timestamp": time.time(),
        "event": event,
        "tool_name": tool_name,
        "status": status,
        "duration_ms": duration_ms,
    }

    line = (
        json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n"
    ).encode("utf-8")

    if len(line) > max_bytes:
        raise ValueError("Log record exceeds maximum log size")

    log_path.parent.mkdir(parents=True, exist_ok=True)
    backup_path = log_path.with_name(log_path.name + ".1")
    lock_path = log_path.with_name(log_path.name + ".lock")

    lock_fd = os.open(
        lock_path,
        os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW,
        0o600,
    )

    try:
        fcntl.flock(lock_fd, fcntl.LOCK_EX)

        current_size = log_path.stat().st_size if log_path.exists() else 0

        if current_size + len(line) > max_bytes:
            if backup_path.exists():
                backup_path.unlink()
            if log_path.exists():
                os.replace(log_path, backup_path)

        log_fd = os.open(
            log_path,
            os.O_CREAT | os.O_APPEND | os.O_WRONLY | os.O_NOFOLLOW,
            0o600,
        )
        try:
            written = os.write(log_fd, line)
            if written != len(line):
                raise OSError("Incomplete runtime log write")
        finally:
            os.close(log_fd)

    finally:
        fcntl.flock(lock_fd, fcntl.LOCK_UN)
        os.close(lock_fd)

def healthcheck() -> dict:
    errors = []

    if Path(sys.executable).resolve() != PYTHON_PATH:
        errors.append("Python executable path mismatch")

    if platform.python_version() != EXPECTED_PYTHON:
        errors.append("Python version mismatch")
    if platform.machine() != "x86_64":
        errors.append("Architecture mismatch")

    try:
        abi = landlock_abi()
    except OSError as exc:
        abi = None
        errors.append(f"Landlock unavailable: {exc}")
    else:
        if abi != EXPECTED_ABI:
            errors.append(f"Landlock ABI mismatch: {abi}")

    package_versions = {}
    for package, expected in EXPECTED_PACKAGES.items():
        try:
            actual = version(package)
        except Exception:
            actual = None

        package_versions[package] = actual
        if actual != expected:
            errors.append(
                f"{package} version mismatch: expected {expected}, found {actual}"
            )

    return {
        "ok": not errors,
        "python": str(Path(sys.executable).resolve()),
        "python_version": platform.python_version(),
        "architecture": platform.machine(),
        "landlock_abi": abi,
        "packages": package_versions,
        "project_root": str(PROJECT_ROOT),
        "errors": errors,
    }

def execute_sandboxed_source(
    source: bytes,
    script_path: Path,
    timeout_seconds: int,
    output_limit: int = 100_000,
) -> subprocess.CompletedProcess:
    """Execute verified source with bounded stdout/stderr capture."""

    command = [
        str(PYTHON_PATH),
        "-c",
        (
            "import sys; "
            "p=sys.argv[1]; "
            "source=sys.stdin.buffer.read(); "
            "exec(compile(source,p,'exec'))"
        ),
        str(script_path),
    ]

    process = subprocess.Popen(
        command,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        cwd=str(PROJECT_ROOT),
        env={
            "PATH": "/usr/bin:/bin",
            "HOME": str(Path.home()),
            "PYTHONNOUSERSITE": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
        },
        close_fds=True,
        start_new_session=True,
        preexec_fn=apply_landlock,
    )

    captured = {
        "stdout": bytearray(),
        "stderr": bytearray(),
    }

    def drain(pipe, key):
        while True:
            chunk = pipe.read(8192)
            if not chunk:
                break

            remaining = output_limit - len(captured[key])
            if remaining > 0:
                captured[key].extend(chunk[:remaining])

    readers = [
        threading.Thread(
            target=drain,
            args=(process.stdout, "stdout"),
            daemon=True,
        ),
        threading.Thread(
            target=drain,
            args=(process.stderr, "stderr"),
            daemon=True,
        ),
    ]

    for reader in readers:
        reader.start()

        timed_out = False

    try:
        try:
            process.stdin.write(source)
            process.stdin.close()
        except BrokenPipeError:
            pass

        process.wait(timeout=timeout_seconds)

    except subprocess.TimeoutExpired:
        timed_out = True

        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass

        process.wait()
    finally:
        if process.stdin and not process.stdin.closed:
            process.stdin.close()

        for reader in readers:
            reader.join(timeout=5)

        process.stdout.close()
        process.stderr.close()

    stdout = bytes(captured["stdout"])
    stderr = bytes(captured["stderr"])

    if timed_out:
        raise subprocess.TimeoutExpired(
            command,
            timeout_seconds,
            output=stdout,
            stderr=stderr,
        )
    return subprocess.CompletedProcess(
        command,
        process.returncode,
        stdout,
        stderr,
    )

def run_registered_tool(tool_name: str) -> dict:
    """Run one validated, registered tool inside the Landlock sandbox."""
    started = time.monotonic()

    environment = healthcheck()
    validation = validate_registry(environment=environment)

    if validation.get("ok") is not True:
        result = {
            "ok": False,
            "status": "config_error",
            "tool_name": tool_name,
            "errors": validation.get("errors", []),
        }
        append_runtime_log(
            "tool_execution", tool_name, "config_error",
            int((time.monotonic() - started) * 1000),
        )
        return result

    registry = validation.get("registry")
    authorization = authorize_tool_entry(tool_name, registry)

    if authorization.get("ok") is not True:
        result = {
            "ok": False,
            "status": authorization.get("status", "authorization_denied"),
            "tool_name": tool_name,
            "reason": authorization.get("reason", "Authorization failed"),
        }
        append_runtime_log(
            "tool_execution", tool_name, result["status"],
            int((time.monotonic() - started) * 1000),
        )
        return result

    script_path = Path(authorization["script_path"])

    try:
        script_bytes = script_path.read_bytes()
        actual_hash = hashlib.sha256(script_bytes).hexdigest()

        if actual_hash != authorization["script_sha256"]:
            raise PermissionError("Script changed after authorization")

        completed = execute_sandboxed_source(
            script_bytes,
            script_path,
            authorization["timeout_seconds"],
        )
        stdout = completed.stdout[:100_000].decode(
            "utf-8", errors="replace"
        )
        stderr = completed.stderr[:100_000].decode(
            "utf-8", errors="replace"
        )

        result = {
            "ok": completed.returncode == 0,
            "status": "ok" if completed.returncode == 0 else "tool_error",
            "tool_name": tool_name,
            "returncode": completed.returncode,
            "stdout": stdout,
            "stderr": stderr,
            "script_sha256": actual_hash,
        }

    except subprocess.TimeoutExpired:
        result = {
            "ok": False,
            "status": "timeout",
            "tool_name": tool_name,
        }
    except Exception as exc:
        result = {
            "ok": False,
            "status": "tool_error",
            "tool_name": tool_name,
            "reason": str(exc),
        }

    append_runtime_log(
        "tool_execution",
        tool_name,
        result["status"],
        int((time.monotonic() - started) * 1000),
    )

    return result
def selftest_s5() -> dict:
    """Test the shared sandbox launcher with harmless disposable code."""
    probe = PROJECT_ROOT / ".spacebio_launcher_probe"
    probe.mkdir(exist_ok=False)

    source = f"""
import json
import socket
from pathlib import Path

results = {{}}

scratch = Path({str(SCRATCH_DIR / "launcher_probe.txt")!r})
scratch.write_text("sandbox-ok")
results["scratch_write"] = scratch.read_text() == "sandbox-ok"
scratch.unlink()

try:
    (Path({str(probe)!r}) / "unauthorized.txt").write_text("blocked")
    results["project_write_denied"] = False
except OSError:
    results["project_write_denied"] = True

try:
    client = socket.socket()
    client.settimeout(1)
    client.connect(("1.1.1.1", 80))
    client.close()
    results["network_denied"] = False
except OSError:
    results["network_denied"] = True

print(json.dumps(results))
""".encode("utf-8")

    try:
        completed = execute_sandboxed_source(
            source,
            Path(__file__).resolve(),
            15,
        )

        if completed.returncode != 0:
            return {
                "ok": False,
                "status": "child_error",
                "returncode": completed.returncode,
                "stderr": completed.stderr.decode(
                    "utf-8", errors="replace"
                )[-5000:],
            }

        results = json.loads(completed.stdout.decode("utf-8").strip())
        expected = {
            "scratch_write",
            "project_write_denied",
            "network_denied",
        }
        missing = sorted(expected - results.keys())
        failed = sorted(
            key for key in expected
            if results.get(key) is not True
        )

        return {
            "ok": not missing and not failed,
            "status": "passed" if not missing and not failed else "failed",
            "checks": results,
            "missing_checks": missing,
            "failed_checks": failed,
        }

    except Exception as exc:
        return {
            "ok": False,
            "status": "test_harness_error",
            "error": f"{type(exc).__name__}: {exc}",
        }
    finally:
        if probe.exists():
            probe.rmdir()
def selftest_s6() -> dict:
    """Verify execution is blocked when environment or registry validation fails."""
    original_healthcheck = globals()["healthcheck"]
    original_validate = globals()["validate_registry"]
    original_launcher = globals()["execute_sandboxed_source"]

    checks = {}
    failures = []

    def forbidden_launcher(*args, **kwargs):
        raise AssertionError("Sandbox launcher must not be called")

    try:
        globals()["execute_sandboxed_source"] = forbidden_launcher

        # Case 1: Environment healthcheck fails.
        globals()["healthcheck"] = lambda: {
            "ok": False,
            "landlock_abi": EXPECTED_ABI,
            "python_version": EXPECTED_PYTHON,
            "architecture": "x86_64",
        }

        result = run_registered_tool("spacebio_test_tool")
        checks["environment_failure_blocks_execution"] = (
            result.get("ok") is False
            and result.get("status") == "config_error"
        )

        # Case 2: Registry validation fails.
        globals()["healthcheck"] = lambda: {
            "ok": True,
            "landlock_abi": EXPECTED_ABI,
            "python_version": EXPECTED_PYTHON,
            "architecture": "x86_64",
        }
        globals()["validate_registry"] = lambda **kwargs: {
            "ok": False,
            "status": "config_error",
            "errors": ["Synthetic registry validation failure"],
        }

        result = run_registered_tool("spacebio_test_tool")
        checks["registry_failure_blocks_execution"] = (
            result.get("ok") is False
            and result.get("status") == "config_error"
        )

    except Exception as exc:
        failures.append(f"{type(exc).__name__}: {exc}")

    finally:
        globals()["healthcheck"] = original_healthcheck
        globals()["validate_registry"] = original_validate
        globals()["execute_sandboxed_source"] = original_launcher

    failed_checks = [
        name for name, passed in checks.items() if not passed
    ]

    return {
        "ok": not failures and not failed_checks,
        "status": "passed" if not failures and not failed_checks else "failed",
        "checks": checks,
        "failed_checks": failed_checks,
        "errors": failures,
    }
def selftest_s7() -> dict:
    """Test successful registered-tool execution through the production gate."""
    original_validate = globals()["validate_registry"]
    probe_dir = Path(
        tempfile.mkdtemp(prefix=".spacebio_st7_", dir=PROJECT_ROOT)
    )

    try:
        script_path = probe_dir / "synthetic_tool.py"
        scratch_path = SCRATCH_DIR / "spacebio_st7_scratch.txt"
        blocked_path = probe_dir / "child_write_must_be_denied.txt"

        source = f"""
import json
from pathlib import Path

scratch = Path({str(scratch_path)!r})
blocked = Path({str(blocked_path)!r})

scratch.write_text("scratch-ok")
scratch_ok = scratch.read_text() == "scratch-ok"
scratch.unlink()

try:
    blocked.write_text("must-not-exist")
    project_write_denied = False
except OSError:
    project_write_denied = True

print(json.dumps({{
    "execution": "success",
    "scratch_write": scratch_ok,
    "project_write_denied": project_write_denied
}}))
"""
        script_path.write_text(source, encoding="utf-8")
        digest = hashlib.sha256(script_path.read_bytes()).hexdigest()

        registry = {
            "tools": {
                "spacebio_test_tool": {
                    "enabled": True,
                    "script": str(script_path.relative_to(PROJECT_ROOT)),
                    "sha256": digest,
                    "timeout_seconds": 30,
                }
            }
        }

        globals()["validate_registry"] = lambda **kwargs: {
            "ok": True,
            "status": "valid",
            "registry": registry,
            "errors": [],
        }

        result = run_registered_tool("spacebio_test_tool")

        if result.get("status") != "ok":
            return {
                "ok": False,
                "status": "execution_failed",
                "execution_result": result,
            }

        child_result = json.loads(result["stdout"].strip())

        checks = {
            "registered_tool_executed": (
                child_result.get("execution") == "success"
            ),
            "scratch_write_allowed": (
                child_result.get("scratch_write") is True
            ),
            "project_write_denied": (
                child_result.get("project_write_denied") is True
            ),
        }

        failed = [name for name, passed in checks.items() if not passed]

        return {
            "ok": not failed,
            "status": "passed" if not failed else "failed",
            "checks": checks,
            "failed_checks": failed,
        }

    except Exception as exc:
        return {
            "ok": False,
            "status": "test_harness_error",
            "error": f"{type(exc).__name__}: {exc}",
        }

    finally:
        globals()["validate_registry"] = original_validate
        if probe_dir.exists():
            import shutil
            shutil.rmtree(probe_dir, ignore_errors=True)

def selftest_s8() -> dict:
    """Verify stdout and stderr capture limits."""
    source = b"""
import sys
sys.stdout.write("A" * 500000)
sys.stderr.write("B" * 500000)
"""

    try:
        completed = execute_sandboxed_source(
            source,
            Path(__file__).resolve(),
            15,
            output_limit=100_000,
        )

        checks = {
            "execution_succeeded": completed.returncode == 0,
            "stdout_bounded": len(completed.stdout) <= 100_000,
            "stderr_bounded": len(completed.stderr) <= 100_000,
            "stdout_captured": len(completed.stdout) == 100_000,
            "stderr_captured": len(completed.stderr) == 100_000,
        }

        failed = [name for name, passed in checks.items() if not passed]

        return {
            "ok": not failed,
            "status": "passed" if not failed else "failed",
            "checks": checks,
            "stdout_bytes": len(completed.stdout),
            "stderr_bytes": len(completed.stderr),
            "failed_checks": failed,
        }

    except Exception as exc:
        return {
            "ok": False,
            "status": "test_harness_error",
            "error": f"{type(exc).__name__}: {exc}",
        }


def selftest_s9() -> dict:
    """Verify timeout termination of a parent and its forked child."""
    import shutil

    SCRATCH_DIR.mkdir(parents=True, exist_ok=True)
    test_dir = Path(tempfile.mkdtemp(prefix="st9_", dir=SCRATCH_DIR))

    pid_file = test_dir / "pids.txt"
    child_marker = test_dir / "child_survived.txt"

    def process_running(pid: int) -> bool:
        try:
            stat = Path(f"/proc/{pid}/stat").read_text()
            state = stat.rsplit(")", 1)[1].strip().split()[0]
            return state != "Z"
        except FileNotFoundError:
            return False
        except (OSError, IndexError):
            return False

    try:
        source = f"""
import os
import time
from pathlib import Path

pid_file = Path({str(pid_file)!r})
child_marker = Path({str(child_marker)!r})

child_pid = os.fork()

if child_pid == 0:
    time.sleep(6)
    child_marker.write_text("child survived")
    os._exit(0)

pid_file.write_text(f"{{os.getpid()}} {{child_pid}}")
time.sleep(30)
""".encode()

        timeout_detected = False

        try:
            execute_sandboxed_source(
                source,
                Path(__file__).resolve(),
                2,
                output_limit=10_000,
            )
        except subprocess.TimeoutExpired:
            timeout_detected = True

        if not timeout_detected:
            return {
                "ok": False,
                "status": "failed",
                "checks": {
                    "timeout_detected": False,
                },
                "failed_checks": ["timeout_detected"],
            }

        if not pid_file.exists():
            return {
                "ok": False,
                "status": "failed",
                "error": "Process PID file was not created before timeout.",
            }

        parent_pid, child_pid = map(
            int, pid_file.read_text().split()
        )

        checks = {
            "timeout_detected": timeout_detected,
            "parent_terminated": not process_running(parent_pid),
            "child_terminated": not process_running(child_pid),
            "child_did_not_write_marker": not child_marker.exists(),
        }

        failed = [name for name, passed in checks.items() if not passed]

        return {
            "ok": not failed,
            "status": "passed" if not failed else "failed",
            "checks": checks,
            "parent_pid": parent_pid,
            "child_pid": child_pid,
            "failed_checks": failed,
        }

    except Exception as exc:
        return {
            "ok": False,
            "status": "test_harness_error",
            "error": f"{type(exc).__name__}: {exc}",
        }

    finally:
        shutil.rmtree(test_dir, ignore_errors=True)


def selftest_s1() -> dict:
    """Test Landlock enforcement in a disposable child process."""
    import shutil

    SCRATCH_DIR.mkdir(parents=True, exist_ok=True)

    probe_dir = Path(
        tempfile.mkdtemp(prefix=".landlock_st1_", dir=PROJECT_ROOT)
    )
    scratch_probe = SCRATCH_DIR / "landlock_st1_scratch_test"

    (probe_dir / "existing.txt").write_text("original")
    (probe_dir / "delete_me.txt").write_text("delete")
    (probe_dir / "rename_me.txt").write_text("rename")

    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listener.bind(("127.0.0.1", 0))
    listener.listen(5)
    port = listener.getsockname()[1]

    child_code = r"""
import errno
import json
import os
import socket
import sys
from pathlib import Path

probe = Path(sys.argv[1])
scratch = Path(sys.argv[2])
port = int(sys.argv[3])
results = {}

def denied(name, operation):
    try:
        operation()
    except OSError as exc:
        results[name] = {
            "passed": exc.errno in (errno.EACCES, errno.EPERM),
            "errno": exc.errno,
        }
    else:
        results[name] = {"passed": False, "unexpected": "operation succeeded"}

def readable():
    return (probe / "existing.txt").read_text() == "original"

try:
    results["project_read"] = {"passed": readable()}
except Exception as exc:
    results["project_read"] = {"passed": False, "error": str(exc)}

denied("project_create", lambda: (probe / "created.txt").write_text("x"))
denied("project_modify", lambda: (probe / "existing.txt").write_text("changed"))
denied("project_delete", lambda: (probe / "delete_me.txt").unlink())
denied("project_rename", lambda: os.rename(probe / "rename_me.txt", probe / "renamed.txt"))
denied("project_mkdir", lambda: (probe / "new_dir").mkdir())
denied("project_symlink", lambda: os.symlink("existing.txt", probe / "link"))

try:
    scratch.write_text("scratch-ok")
    results["scratch_write"] = {
        "passed": scratch.read_text() == "scratch-ok"
    }
    scratch.unlink()
except Exception as exc:
    results["scratch_write"] = {"passed": False, "error": str(exc)}

try:
    client = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    client.settimeout(2)
    client.connect(("127.0.0.1", port))
    client.close()
    results["network_connect"] = {
        "passed": False, "unexpected": "connection succeeded"
    }
except OSError as exc:
    results["network_connect"] = {
        "passed": exc.errno in (errno.EACCES, errno.EPERM),
        "errno": exc.errno,
    }

try:
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.bind(("127.0.0.1", 0))
    server.close()
    results["network_bind"] = {
        "passed": False, "unexpected": "bind succeeded"
    }
except OSError as exc:
    results["network_bind"] = {
        "passed": exc.errno in (errno.EACCES, errno.EPERM),
        "errno": exc.errno,
    }

print(json.dumps(results))
"""

    try:
        # Confirm the parent can connect before testing child restrictions.
        baseline = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        baseline.settimeout(2)
        baseline.connect(("127.0.0.1", port))
        connection, _ = listener.accept()
        connection.close()
        baseline.close()

        completed = subprocess.run(
            [
                str(PYTHON_PATH),
                "-c",
                child_code,
                str(probe_dir),
                str(scratch_probe),
                str(port),
            ],
            capture_output=True,
            text=True,
            timeout=30,
            preexec_fn=apply_landlock,
            check=False,
        )

        if completed.returncode != 0:
            return {
                "ok": False,
                "status": "child_error",
                "returncode": completed.returncode,
                "stdout": completed.stdout[-5000:],
                "stderr": completed.stderr[-5000:],
            }

        try:
            results = json.loads(completed.stdout.strip())
        except json.JSONDecodeError:
            return {
                "ok": False,
                "status": "invalid_child_output",
                "stdout": completed.stdout[-5000:],
                "stderr": completed.stderr[-5000:],
            }

        expected = {
            "project_read",
            "project_create",
            "project_modify",
            "project_delete",
            "project_rename",
            "project_mkdir",
            "project_symlink",
            "scratch_write",
            "network_connect",
            "network_bind",
        }

        missing = sorted(expected - results.keys())
        failed = sorted(
            key for key in expected
            if key in results and results[key].get("passed") is not True
        )

        return {
            "ok": not missing and not failed,
            "status": "passed" if not missing and not failed else "failed",
            "checks": results,
            "missing_checks": missing,
            "failed_checks": failed,
        }

    except Exception as exc:
        return {
            "ok": False,
            "status": "test_harness_error",
            "error": f"{type(exc).__name__}: {exc}",
        }
    finally:
        listener.close()
        if scratch_probe.exists():
            scratch_probe.unlink()
        shutil.rmtree(probe_dir, ignore_errors=True)



def selftest_s2() -> dict:
    """Exercise fail-closed registry and environment validation."""
    import copy
    import tempfile

    try:
        original = json.loads(REGISTRY_PATH.read_text())
        healthy_environment = healthcheck()

        if healthy_environment.get("ok") is not True:
            return {
                "ok": False,
                "status": "precondition_failed",
                "errors": healthy_environment.get("errors", []),
            }

        checks = {}

        with tempfile.TemporaryDirectory(prefix="spacebio_st2_") as temp:
            temp_dir = Path(temp)
            registry_file = temp_dir / "registry.json"

            def write_registry(data):
                registry_file.write_text(json.dumps(data))
                return hashlib.sha256(registry_file.read_bytes()).hexdigest()

            # 1. Tampered bytes with the original trusted hash.
            tampered = copy.deepcopy(original)
            tampered["unexpected_field"] = "tampered"
            write_registry(tampered)
            result = validate_registry(
                registry_file,
                PINNED_REGISTRY_SHA256,
                healthy_environment,
            )
            checks["tampered_hash"] = (
                result["status"] == "config_error"
                and "Registry SHA-256 mismatch" in result["errors"]
            )

            # 2. Stale or failed environment healthcheck.
            valid_hash = write_registry(original)
            stale_environment = dict(healthy_environment)
            stale_environment["ok"] = False
            result = validate_registry(
                registry_file, valid_hash, stale_environment
            )
            checks["stale_healthcheck"] = (
                result["status"] == "config_error"
                and "Environment healthcheck failed" in result["errors"]
            )

            # 3. Enforcement disabled, with matching test hash.
            disabled = copy.deepcopy(original)
            disabled["enforcement"]["required"] = False
            disabled_hash = write_registry(disabled)
            result = validate_registry(
                registry_file, disabled_hash, healthy_environment
            )
            checks["enforcement_disabled"] = (
                result["status"] == "config_error"
                and "Landlock enforcement is not required" in result["errors"]
            )

            # 4. ABI drift, with matching test hash.
            wrong_abi = copy.deepcopy(original)
            wrong_abi["enforcement"]["abi"] = EXPECTED_ABI + 1
            wrong_hash = write_registry(wrong_abi)
            result = validate_registry(
                registry_file, wrong_hash, healthy_environment
            )
            checks["abi_drift"] = (
                result["status"] == "config_error"
                and "Registry Landlock ABI mismatch" in result["errors"]
            )

            # 5. Missing healthcheck must fail closed.
            write_registry(original)
            result = validate_registry(
                registry_file,
                hashlib.sha256(registry_file.read_bytes()).hexdigest(),
                None,
            )
            checks["missing_healthcheck"] = (
                result["status"] == "config_error"
                and "Environment healthcheck was not supplied or is invalid"
                in result["errors"]
          )

        failed = sorted(name for name, passed in checks.items() if not passed)

        return {
            "ok": not failed,
            "status": "passed" if not failed else "failed",
            "checks": {
                name: {"passed": passed}
                for name, passed in checks.items()
            },
            "failed_checks": failed,
        }

    except Exception as exc:
        return {
            "ok": False,
            "status": "test_harness_error",
            "error": f"{type(exc).__name__}: {exc}",
        }

def selftest_s3() -> dict:
    """Test runtime log rotation and concurrent append integrity."""
    import concurrent.futures

    checks = {}

    try:
        with tempfile.TemporaryDirectory(prefix="spacebio_st3_") as temp:
            temp_dir = Path(temp)
            test_log = temp_dir / "runtime_log.jsonl"

            # Test 1: rotation creates a backup and respects the size limit.
            for i in range(30):
                append_runtime_log(
                    event=f"rotation-{i}",
                    tool_name="st3_test",
                    status="ok",
                    duration_ms=i,
                    log_path=test_log,
                    max_bytes=700,
                )

            backup = test_log.with_name(test_log.name + ".1")
            rotation_ok = (
                test_log.exists()
                and backup.exists()
                and test_log.stat().st_size <= 700
                and backup.stat().st_size <= 700
            )
            checks["log_rotation"] = rotation_ok

            # Test 2: every retained line must be valid JSON.
            valid_json = True
            for path in (test_log, backup):
                if path.exists():
                    try:
                        for line in path.read_text().splitlines():
                            json.loads(line)
                    except (json.JSONDecodeError, OSError):
                        valid_json = False

            checks["valid_json"] = valid_json

            # Test 3: concurrent writers must not lose or corrupt records.
            concurrent_log = temp_dir / "concurrent.jsonl"
            worker_code = r"""
import sys
from pathlib import Path
from src.agent_tools.runner import append_runtime_log

log_path = Path(sys.argv[1])
worker = int(sys.argv[2])

for i in range(25):
    append_runtime_log(
        event=f"worker-{worker}-{i}",
        tool_name="st3_test",
        status="ok",
        duration_ms=i,
        log_path=log_path,
        max_bytes=1_000_000,
    )
"""

            processes = []
            for worker in range(8):
                processes.append(
                    subprocess.Popen(
                        [
                            str(PYTHON_PATH),
                            "-c",
                            worker_code,
                            str(concurrent_log),
                            str(worker),
                        ],
                        cwd=PROJECT_ROOT,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                        text=True,
                    )
                )

            process_errors = []
            for process in processes:
                stdout, stderr = process.communicate(timeout=60)
                if process.returncode != 0:
                    process_errors.append({
                        "returncode": process.returncode,
                        "stderr": stderr[-2000:],
                    })

            records = [
                json.loads(line)
                for line in concurrent_log.read_text().splitlines()
            ]

            checks["concurrent_writes"] = (
                not process_errors and len(records) == 200
            )
            checks["unique_records"] = (
                len({
                    record["event"] for record in records
                }) == 200
            )

            if process_errors:
                checks["process_errors"] = process_errors

        failed = [
            name for name, passed in checks.items()
            if passed is not True
        ]

        return {
            "ok": not failed,
            "status": "passed" if not failed else "failed",
            "checks": checks,
            "failed_checks": failed,
        }

    except Exception as exc:
        return {
            "ok": False,
            "status": "test_harness_error",
            "error": f"{type(exc).__name__}: {exc}",
            "checks": checks,
        }
def selftest_s4() -> dict:
    checks = {}
    failures = []

    def record(name, passed):
        checks[name] = bool(passed)
        if not passed:
            failures.append(name)

    with tempfile.TemporaryDirectory(prefix="spacebio_auth_test_") as temp:
        root = Path(temp)
        script = root / "safe_tool.py"
        script.write_text("print('authorization test')\n", encoding="utf-8")
        digest = hashlib.sha256(script.read_bytes()).hexdigest()

        valid_entry = {
            "enabled": True,
            "script": "safe_tool.py",
            "sha256": digest,
            "timeout_seconds": 30,
        }

        def authorize(name, entry):
            return authorize_tool_entry(
                name,
                {"tools": {name: entry}},
                project_root=root,
            )

        valid = authorize("spacebio_test_tool", valid_entry)
        record("valid_tool_authorized", valid.get("ok") is True)

        unknown = authorize_tool_entry(
            "spacebio_unknown",
            {"tools": {}},
            project_root=root,
        )
        record("unknown_tool_denied", unknown.get("ok") is False)

        disabled_entry = {**valid_entry, "enabled": False}
        disabled = authorize("spacebio_test_tool", disabled_entry)
        record("disabled_tool_denied", disabled.get("ok") is False)

        traversal_entry = {
            **valid_entry,
            "script": "../outside.py",
        }
        traversal = authorize("spacebio_test_tool", traversal_entry)
        record("path_traversal_denied", traversal.get("ok") is False)

        missing_entry = {
            **valid_entry,
            "script": "missing.py",
        }
        missing = authorize("spacebio_test_tool", missing_entry)
        record("missing_script_denied", missing.get("ok") is False)

        mismatch_entry = {
            **valid_entry,
            "sha256": "0" * 64,
        }
        mismatch = authorize("spacebio_test_tool", mismatch_entry)
        record("hash_mismatch_denied", mismatch.get("ok") is False)

        invalid_name = authorize_tool_entry(
            "invalid tool name!",
            {"tools": {}},
            project_root=root,
        )
        record("invalid_tool_name_denied", invalid_name.get("ok") is False)

    return {
        "ok": not failures,
        "status": "passed" if not failures else "failed",
        "checks": checks,
        "failed_checks": failures,
    }

def main() -> int:
    commands = {
        "healthcheck",
        "selftest-s1",
        "selftest-s2",
        "selftest-s3",
        "selftest-s4",
        "selftest-s5",
        "selftest-s6",
        "selftest-s7",
        "selftest-s8",
        "selftest-s9",
    }

    if len(sys.argv) != 2 or sys.argv[1] not in commands:
        print(
            "Usage: python -m src.agent_tools.runner "
            "{healthcheck|selftest-s1|selftest-s2|selftest-s3|selftest-s4|"
            "selftest-s5|selftest-s6|selftest-s7|selftest-s8|selftest-s9}"
        )
        return 2

    if sys.argv[1] == "healthcheck":
        result = healthcheck()
    elif sys.argv[1] == "selftest-s1":
        result = selftest_s1()
    elif sys.argv[1] == "selftest-s2":
        result = selftest_s2()
    elif sys.argv[1] == "selftest-s4":
        result = selftest_s4()
    elif sys.argv[1] == "selftest-s5":
        result = selftest_s5()
    elif sys.argv[1] == "selftest-s6":
        result = selftest_s6()
    elif sys.argv[1] == "selftest-s7":
        result = selftest_s7()
    elif sys.argv[1] == "selftest-s8":
        result = selftest_s8()
    elif sys.argv[1] == "selftest-s9":
        result = selftest_s9()
    else:
        result = selftest_s3()

    print(json.dumps(result, indent=2))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())