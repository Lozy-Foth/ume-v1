"""Create the GitHub repository and push Ume v1 to it.

Run this yourself, in your own terminal:

    python cloud/publish_github.py

The script asks for your GitHub username and a personal access token with
repository write access. The token is held in memory for the duration of the
run, is passed to git through a temporary askpass helper, and is never written
to disk or to the git configuration.
"""

from __future__ import annotations

import getpass
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
API = "https://api.github.com"


def find_git() -> str:
    """Locate the git executable, PATH first, then the usual install spots."""
    from shutil import which

    found = which("git")
    if found:
        return found
    candidates = [
        Path(r"H:\my\Minimax\Ume\.tools\mingit\cmd\git.exe"),
        Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Git" / "cmd" / "git.exe",
        Path("C:/Program Files/Git/cmd/git.exe"),
    ]
    for candidate in candidates:
        if candidate.exists():
            return str(candidate)
    raise SystemExit("git was not found, install it or add it to PATH")


GIT = None


def run(command, cwd=None, env=None):
    if command and command[0] == "git":
        command = [GIT] + command[1:]
    printable = [part if "TOKEN" not in part.upper() else "***" for part in command]
    print("+", " ".join(printable), flush=True)
    result = subprocess.run(command, cwd=str(cwd or ROOT), env=env, capture_output=True, text=True)
    if result.stdout.strip():
        print(result.stdout.strip())
    if result.returncode != 0:
        print(result.stderr.strip(), file=sys.stderr)
        raise SystemExit(f"command failed with exit code {result.returncode}")
    return result


def main() -> int:
    global GIT
    GIT = find_git()
    print("Ume v1 - publish to GitHub")
    print(f"  repository root: {ROOT}")
    print(f"  git             : {GIT}")

    repo_name = input("Repository name [ume-v1]: ").strip() or "ume-v1"
    visibility = (input("Visibility, public or private [public]: ").strip() or "public").lower()
    if visibility not in ("public", "private"):
        raise SystemExit("visibility must be public or private")
    user = input("GitHub username: ").strip()
    if not user:
        raise SystemExit("a GitHub username is required")
    token = os.environ.get("GITHUB_TOKEN", "").strip()
    if not token:
        token = getpass.getpass("Personal access token (repository write): ").strip()
    if not token:
        raise SystemExit("a personal access token is required")

    headers = {
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "Authorization": f"Bearer {token}",
    }

    print("\n--- creating the repository ---")
    response = requests.post(
        f"{API}/user/repos",
        headers=headers,
        json={
            "name": repo_name,
            "private": visibility == "private",
            "description": "Ume v1 - a pure neural English language model trained on English Wikipedia",
            "has_issues": True,
            "has_wiki": False,
        },
        timeout=60,
    )
    if response.status_code == 201:
        repo_url = response.json()["html_url"]
        print(f"created {repo_url}")
    elif response.status_code == 422:
        repo_url = f"https://github.com/{user}/{repo_name}"
        print(f"the repository already exists, reusing {repo_url}")
    else:
        print(response.text[:400], file=sys.stderr)
        raise SystemExit(f"could not create the repository (HTTP {response.status_code})")

    print("\n--- identity and commit ---")
    run(["git", "config", "user.name", user])
    run(["git", "config", "user.email", f"{user}@users.noreply.github.com"])
    run(["git", "add", "-A"])
    status = run(["git", "status", "--short"])
    if status.stdout.strip():
        run(["git", "commit", "-m", "Ume v1: pure neural English model trained on Wikipedia"])
    else:
        print("nothing to commit, the tree is already clean")

    print("\n--- remote ---")
    remote = f"https://github.com/{user}/{repo_name}.git"
    existing = subprocess.run(
        ["git", "remote"], cwd=str(ROOT), capture_output=True, text=True
    ).stdout.split()
    if "origin" in existing:
        run(["git", "remote", "set-url", "origin", remote])
    else:
        run(["git", "remote", "add", "origin", remote])
    print(f"origin = {remote}")

    print("\n--- push ---")
    with tempfile.TemporaryDirectory() as tmp:
        askpass = Path(tmp) / "askpass.cmd"
        askpass.write_text(
            "@echo off\r\n"
            "echo %~1 | findstr /I \"username\" >nul\r\n"
            "if not errorlevel 1 (\r\n"
            "  echo %UME_GITHUB_USER%\r\n"
            ") else (\r\n"
            "  echo %UME_GITHUB_TOKEN%\r\n"
            ")\r\n",
            encoding="utf-8",
        )
        env = dict(os.environ)
        env["UME_GITHUB_TOKEN"] = token
        env["UME_GITHUB_USER"] = user
        env["GIT_ASKPASS"] = str(askpass)
        env["GIT_TERMINAL_PROMPT"] = "0"
        env["GIT_USERNAME"] = user
        run(["git", "push", "-u", "origin", "main"], env=env)

    print("\n--- verification ---")
    check = requests.get(f"{API}/repos/{user}/{repo_name}", headers=headers, timeout=60)
    if check.status_code == 200:
        payload = check.json()
        print(f"repository  : {payload['html_url']}")
        print(f"visibility  : {'private' if payload['private'] else 'public'}")
        print(f"default     : {payload['default_branch']}")
    else:
        print(f"could not read the repository back (HTTP {check.status_code})")

    print("\ndone. The CI workflow runs on every push:")
    print(f"  {repo_url}/actions")
    print("\nStart a training run from the Actions tab, workflow 'train'.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
