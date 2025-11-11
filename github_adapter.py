#!/usr/bin/env python3
"""
Unresumed – GitHub Collector Adapter (PoC)

- Collector: pulls authorized GitHub data and emits JSONL documents.
- Indexer/Matcher: intentionally out of scope (kept separate).

Auth: use a user-scoped OAuth access token or PAT via env GITHUB_TOKEN or --token flag.
"""

from __future__ import annotations
import argparse
import json
import os
import re
import sys
import time
from dataclasses import dataclass, asdict
from typing import Dict, Iterable, List, Optional, Tuple

import requests
from pydantic import BaseModel, Field


GITHUB_API = "https://api.github.com"
DEFAULT_PER_PAGE = 100
SESSION = requests.Session()


# ---------- Utilities ----------

def _auth_header(token: Optional[str]) -> Dict[str, str]:
    t = token or os.getenv("GITHUB_TOKEN") or ""
    if not t:
        raise SystemExit("Missing token: set GITHUB_TOKEN or pass --token")
    return {"Authorization": f"Bearer {t}", "Accept": "application/vnd.github+json"}


def _sleep_for_rate_limit(resp: requests.Response) -> None:
    """If we're close to rate limit, back off politely."""
    try:
        rem = int(resp.headers.get("X-RateLimit-Remaining", "1"))
        reset = int(resp.headers.get("X-RateLimit-Reset", "0"))
    except ValueError:
        return
    if rem <= 1:
        now = int(time.time())
        sleep_s = max(0, reset - now) + 2
        time.sleep(sleep_s)


def _get_paginated(url: str, headers: Dict[str, str], params: Dict[str, str] | None = None) -> Iterable[dict]:
    """Yield JSON items across paginated GitHub responses."""
    page = 1
    while True:
        p = params.copy() if params else {}
        p.update({"per_page": str(DEFAULT_PER_PAGE), "page": str(page)})
        resp = SESSION.get(url, headers=headers, params=p, timeout=30)
        if resp.status_code == 304:
            break
        if resp.status_code >= 400:
            raise RuntimeError(f"GET {url} -> {resp.status_code}: {resp.text[:300]}")
        data = resp.json()
        if isinstance(data, list):
            if not data:
                break
            for item in data:
                yield item
        else:
            # Non-list responses (e.g., single object) — return once
            yield data
            break
        _sleep_for_rate_limit(resp)
        page += 1


def _simple_get(url: str, headers: Dict[str, str], params: Dict[str, str] | None = None) -> dict | list:
    resp = SESSION.get(url, headers=headers, params=params, timeout=30)
    if resp.status_code >= 400:
        raise RuntimeError(f"GET {url} -> {resp.status_code}: {resp.text[:300]}")
    _sleep_for_rate_limit(resp)
    return resp.json()


def _owner_repo_from_url(s: str) -> Tuple[str, str]:
    """
    Accepts "owner/repo" or full URL "https://github.com/owner/repo".
    """
    m = re.search(r"github\.com/([^/]+)/([^/]+)", s)
    if m:
        return m.group(1), m.group(2)
    if "/" in s:
        parts = s.split("/")
        if len(parts) == 2:
            return parts[0], parts[1]
    raise ValueError(f"Cannot parse repo from: {s}")


# ---------- Output models ----------

class RepoLanguages(BaseModel):
    bytes_by_language: Dict[str, int] = Field(default_factory=dict)


class ReleaseAsset(BaseModel):
    name: str
    download_count: int


class ReleaseInfo(BaseModel):
    tag_name: Optional[str]
    assets: List[ReleaseAsset] = Field(default_factory=list)


class ContributorInfo(BaseModel):
    login: Optional[str]
    contributions: int


class CommitInfo(BaseModel):
    sha: str
    author_login: Optional[str]
    committer_login: Optional[str]
    verified: Optional[bool]
    message_preview: Optional[str]
    date: Optional[str]
    co_authors: List[str] = Field(default_factory=list)


class RepoRecord(BaseModel):
    adapter: str = "github"
    owner: str
    repo: str
    repo_id: int
    private: bool
    fork: bool
    archived: bool
    created_at: Optional[str]
    pushed_at: Optional[str]
    updated_at: Optional[str]
    default_branch: Optional[str]
    description: Optional[str]
    license: Optional[str]
    topics: List[str] = Field(default_factory=list)
    homepage: Optional[str]
    size_kb: Optional[int]

    stars: int = 0
    forks: int = 0
    watchers: int = 0
    open_issues: int = 0

    languages: RepoLanguages = Field(default_factory=RepoLanguages)
    latest_release: Optional[ReleaseInfo] = None
    contributors: List[ContributorInfo] = Field(default_factory=list)
    commits_sample: List[CommitInfo] = Field(default_factory=list)

    # Authenticity/provenance heuristics
    candidate_login: Optional[str] = None
    percent_commits_by_candidate: Optional[float] = None
    candidate_has_push_access: Optional[bool] = None
    has_ci_indicators: Optional[bool] = None  # .github/workflows or CI files present


# ---------- Collector ----------

class GitHubCollector:
    """
    Thin adapter wrapper over the GitHub REST API for Unresumed collector layer.
    """

    def __init__(self, token: Optional[str] = None):
        self.headers = _auth_header(token)

    # ---- Entry points

    def collect_user(self, user: str) -> Iterable[RepoRecord]:
        """Collect all *owned* repositories for a user."""
        # List repos the user owns (public + private for OAuth/PAT if permitted)
        url = f"{GITHUB_API}/users/{user}/repos"
        for repo in _get_paginated(url, self.headers, params={"type": "owner", "sort": "pushed"}):
            yield self._collect_repo(user, repo["owner"]["login"], repo["name"])

    def collect_repos(self, repos: List[str], candidate_login: Optional[str] = None) -> Iterable[RepoRecord]:
        for r in repos:
            owner, repo = _owner_repo_from_url(r)
            yield self._collect_repo(candidate_login or owner, owner, repo)

    # ---- Internals

    def _collect_repo(self, candidate_login: Optional[str], owner: str, repo: str) -> RepoRecord:
        base = f"{GITHUB_API}/repos/{owner}/{repo}"
        meta = _simple_get(base, self.headers)

        # Basic metadata
        record = RepoRecord(
            owner=owner, repo=repo, repo_id=meta["id"],
            private=bool(meta.get("private")), fork=bool(meta.get("fork")),
            archived=bool(meta.get("archived")),
            created_at=meta.get("created_at"), pushed_at=meta.get("pushed_at"), updated_at=meta.get("updated_at"),
            default_branch=meta.get("default_branch"),
            description=meta.get("description"),
            license=(meta.get("license") or {}).get("spdx_id") if meta.get("license") else None,
            topics=meta.get("topics") or [],
            homepage=meta.get("homepage"),
            size_kb=meta.get("size"),
            stars=meta.get("stargazers_count") or 0,
            forks=meta.get("forks_count") or 0,
            watchers=meta.get("subscribers_count") or 0,
            open_issues=meta.get("open_issues_count") or 0,
            candidate_login=candidate_login,
        )

        # Languages
        langs = _simple_get(f"{base}/languages", self.headers)
        record.languages = RepoLanguages(bytes_by_language=langs or {})

        # Latest release and downloads
        try:
            rels = list(_get_paginated(f"{base}/releases", self.headers))
            if rels:
                latest = rels[0]
                assets = [ReleaseAsset(name=a["name"], download_count=a["download_count"]) for a in latest.get("assets", [])]
                record.latest_release = ReleaseInfo(tag_name=latest.get("tag_name"), assets=assets)
        except RuntimeError:
            pass  # Not all repos have releases

        # Contributors (authoritative contributions count)
        try:
            contribs = list(_get_paginated(f"{base}/contributors", self.headers))
            record.contributors = [ContributorInfo(login=c.get("login"), contributions=c.get("contributions", 0)) for c in contribs]
        except RuntimeError:
            pass

        # Commit sample authored by candidate (recent 200 max)
        authored_commits, total_commits = self._authored_commit_sample(owner, repo, candidate_login)
        record.commits_sample = authored_commits
        record.percent_commits_by_candidate = (
            round(100.0 * len(authored_commits) / total_commits, 2) if total_commits else None
        )

        # Check if candidate has push/admin permission (requires token with repo read:org scope for org repos)
        record.candidate_has_push_access = self._has_push_access(owner, repo)

        # CI indicators
        record.has_ci_indicators = self._has_ci(owner, repo)

        return record

    def _authored_commit_sample(self, owner: str, repo: str, candidate_login: Optional[str]) -> Tuple[List[CommitInfo], int]:
        """
        Pull a bounded sample of recent commits and filter for candidate authored.
        We also return a rough total (recent window) for denominator.
        """
        base = f"{GITHUB_API}/repos/{owner}/{repo}/commits"
        all_recent = list(_get_paginated(base, self.headers, params={"per_page": str(DEFAULT_PER_PAGE)}))
        total = len(all_recent)
        result: List[CommitInfo] = []
        if not candidate_login:
            return (result, total)

        for c in all_recent[:200]:
            author_login = (c.get("author") or {}).get("login")
            committer_login = (c.get("committer") or {}).get("login")
            if author_login == candidate_login or committer_login == candidate_login:
                commit = c.get("commit") or {}
                ver = (c.get("commit") or {}).get("verification") or {}
                msg = (commit.get("message") or "")[:120]
                # detect co-authors: "Co-authored-by: name <email>"
                co_authors = re.findall(r"Co-authored-by:\s*([^<]+)<", commit.get("message") or "", flags=re.I)
                result.append(
                    CommitInfo(
                        sha=c.get("sha"),
                        author_login=author_login,
                        committer_login=committer_login,
                        verified=bool(ver.get("verified")),
                        message_preview=msg,
                        date=(commit.get("author") or {}).get("date"),
                        co_authors=[s.strip() for s in co_authors],
                    )
                )
        return (result, total)

    def _has_push_access(self, owner: str, repo: str) -> Optional[bool]:
        """
        Check viewer's permissions on the repo. If token lacks scopes, return None.
        """
        try:
            perm = _simple_get(f"{GITHUB_API}/repos/{owner}/{repo}", self.headers).get("permissions") or {}
            return bool(perm.get("push") or perm.get("admin"))
        except Exception:
            return None

    def _has_ci(self, owner: str, repo: str) -> bool:
        """
        Heuristic: check if .github/workflows exists or common CI files present.
        We avoid heavy content traversal; probe directory listing endpoints.
        """
        def exists(path: str) -> bool:
            url = f"{GITHUB_API}/repos/{owner}/{repo}/contents/{path}"
            try:
                _ = _simple_get(url, self.headers)
                return True
            except Exception:
                return False

        ci_paths = [
            ".github/workflows",
            ".circleci/config.yml",
            ".gitlab-ci.yml",
            "azure-pipelines.yml",
            "Jenkinsfile",
        ]
        return any(exists(p) for p in ci_paths)


# ---------- CLI ----------

def write_jsonl(records: Iterable[RepoRecord], outfile: str) -> None:
    os.makedirs(os.path.dirname(outfile) or ".", exist_ok=True)
    with open(outfile, "w", encoding="utf-8") as f:
        for r in records:
            f.write(r.model_dump_json() + "\n")


def summarize_jsonl(infile: str) -> None:
    total_repos = 0
    total_stars = 0
    with open(infile, "r", encoding="utf-8") as f:
        for line in f:
            total_repos += 1
            rec = RepoRecord.model_validate_json(line)
            total_stars += rec.stars
    print(json.dumps({"repos": total_repos, "stars": total_stars}, indent=2))


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="github_adapter", description="Unresumed GitHub Collector (PoC)")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_collect = sub.add_parser("collect", help="Collect repos for a user or list of repos")
    p_collect.add_argument("--user", help="GitHub username (owned repos)")
    p_collect.add_argument("--repos", help="Comma-separated repos: owner1/repo1,owner2/repo2")
    p_collect.add_argument("--out", required=True, help="Output JSONL file")
    p_collect.add_argument("--token", help="GitHub token (else GITHUB_TOKEN env)")

    p_sum = sub.add_parser("summarize", help="Summarize JSONL output")
    p_sum.add_argument("--in", dest="infile", required=True)

    args = parser.parse_args(argv)

    if args.cmd == "collect":
        collector = GitHubCollector(token=args.token)
        if not args.user and not args.repos:
            parser.error("Provide --user or --repos")
        if args.repos:
            repos = [s.strip() for s in args.repos.split(",") if s.strip()]
            # If --user not provided, candidate_login is inferred per repo owner
            records = collector.collect_repos(repos, candidate_login=args.user)
        else:
            records = collector.collect_user(args.user)
        write_jsonl(records, args.out)
        print(f"Wrote {args.out}")
        return 0

    if args.cmd == "summarize":
        summarize_jsonl(args.infile)
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())

