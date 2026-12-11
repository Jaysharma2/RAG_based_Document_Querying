# Privacy remediation plan: purge a third-party document from git history

> **STATUS: NOT EXECUTED — awaiting owner confirmation.**
> Nothing in this file has been run. Rewriting history changes **every commit hash** in this
> repository (the files were added in the root commit), so it needs an explicit decision by the owner.

## 1. What is affected (paths only — do not open or share the files)

| Path | Added in | Deleted from HEAD in | Still in history? |
|---|---|---|---|
| `data/ML_CV_DL.pdf` | `7223bd6` (initial commit, 2024-08-16) | `3046be2` | **Yes** |
| `chroma/` (`chroma.sqlite3` + one HNSW segment directory) | `7223bd6` | `6481f64` | **Yes** |

The PDF is another person's CV including personal contact details. The `chroma/` vector store was
built from that PDF, so its SQLite file also contains the extracted text. Deleting files in a later
commit does **not** remove them from the repository: anyone can still check out `7223bd6`, and
GitHub serves the old commit, blob and "raw" URLs.

Do not reproduce, quote, demo or link to any content of these files, including in issues, PRs or the
GitHub Support request.

Going forward, `data/` and `chroma/` (and `*.sqlite3`) are listed in `.gitignore`. Versioned example
data lives only in `examples/synthetic_corpus/` and is synthetic.

## 2. Before you start (checklist)

1. Decide which branches you want to keep. The v2 work now sits on the local `master` (15 commits on
   top of the old tip `746e4a2`, **not pushed**). The local branch `old-work` points at `746e4a2` and
   therefore carries the history that contains the file to purge — **never push `old-work`** unless it
   has been rewritten. See step 6 for how to carry `master` over the rewrite.
2. Check for open pull requests and forks (they keep the old commits; see section 5):
   ```bash
   gh pr list --repo Jaysharma2/RAG_based_Document_Querying --state all
   gh api repos/Jaysharma2/RAG_based_Document_Querying/forks --jq '.[].full_name'
   ```
3. Install `git-filter-repo` (the tool GitHub recommends), e.g. `pipx install git-filter-repo` or
   `pip install --user git-filter-repo`. Check the version with `git filter-repo --version`.
4. Work in a **fresh mirror clone** in a scratch directory, not in your everyday working copy.

## 3. Option A (recommended): `git filter-repo`

```bash
# 3.1 fresh mirror clone (all branches and tags)
cd "$(mktemp -d)"
git clone --mirror https://github.com/Jaysharma2/RAG_based_Document_Querying.git
cd RAG_based_Document_Querying.git

# 3.2 record what will change (commit list only, no file contents)
git log --all --oneline -- data/ML_CV_DL.pdf chroma/
git count-objects -vH            # note size-pack before

# 3.3 rewrite every ref, dropping both paths from every commit
git filter-repo --invert-paths --path data/ML_CV_DL.pdf --path chroma/
#   With git-filter-repo >= 2.47 you can add --sensitive-data-removal, which also prints the
#   "first changed commits" list that GitHub Support asks for in section 4:
#   git filter-repo --sensitive-data-removal --invert-paths --path data/ML_CV_DL.pdf --path chroma/

# 3.4 verify locally: BOTH commands must print nothing
git log --all --oneline -- data/ML_CV_DL.pdf chroma/
git rev-list --all --objects | grep -E ' (data/ML_CV_DL\.pdf|chroma)(/|$)' || echo "OK: no matching objects"
git count-objects -vH            # size-pack should be much smaller than in 3.2

# 3.5 filter-repo may remove the 'origin' remote as a safety measure; re-add it if missing
git remote -v
git remote get-url origin || git remote add origin https://github.com/Jaysharma2/RAG_based_Document_Querying.git
```

Expected effect: the two "Delete chroma directory" / "Delete data/ML_CV_DL.pdf" commits become
empty and are pruned; every remaining commit gets a new hash.

## 4. Force-push the rewritten history

```bash
# from inside the rewritten mirror clone
git push --force --mirror origin
#   --mirror pushes every branch and tag (and deletes remote refs that no longer exist locally).
#   Errors for refs/pull/* are expected: pull-request refs are read-only on GitHub and can only
#   be cleaned up by GitHub Support (next section).

# equivalent, more explicit alternative if you prefer not to use --mirror:
git push --force --all origin
git push --force --tags origin
```

Verify from a brand-new clone:

```bash
cd "$(mktemp -d)"
git clone https://github.com/Jaysharma2/RAG_based_Document_Querying.git verify && cd verify
git log --all --oneline -- data/ML_CV_DL.pdf chroma/      # must print nothing
git count-objects -vH
```

## 5. Ask GitHub Support to purge cached views and unreachable objects

Force-pushing does not delete the old commits on GitHub's side: they stay reachable by SHA
(e.g. `https://github.com/Jaysharma2/RAG_based_Document_Querying/commit/7223bd6`), through PR refs,
and in cached views until GitHub garbage-collects them.

1. Open <https://support.github.com/contact> and choose the request type for **removing sensitive
   data / removing cached views** (GitHub docs: "Removing sensitive data from a repository").
2. Provide, without attaching or quoting the document itself:
   - repository: `Jaysharma2/RAG_based_Document_Querying`;
   - the affected paths: `data/ML_CV_DL.pdf`, `chroma/` (contains personal data of a third party);
   - the old commits that contained them: `7223bd6` (added), `6481f64`, `3046be2` (deletions), and the
     "first changed commits" list printed by `--sensitive-data-removal` if you used it;
   - confirmation that you have already rewritten and force-pushed all branches and tags;
   - a request to remove cached views, dereference/garbage-collect the unreachable objects, and
     clean up any pull-request refs and forks that still reference them.
3. After Support confirms, check that the old commit URL above returns 404.

## 6. Afterwards: local clones, `master` and `old-work`

* Every existing clone (including this working copy) still contains the old objects. Delete old
  clones and re-clone, or at least never push from them again: a plain `git push` from an old clone
  can re-introduce the purged history.
* If the local `master` (with the v2 commits) was **not** pushed before the purge, transplant its new
  commits onto the rewritten remote master (they do not touch the purged paths, so this should apply
  cleanly), and re-create `old-work` from the rewritten history:
  ```bash
  cd /path/to/RAG_based_Document_Querying          # this working copy
  git fetch origin
  git rebase --onto origin/master 746e4a2 master    # 746e4a2 = old master tip (= old-work)
  git branch -f old-work origin/master              # old-work = rewritten old tip, no purged file
  git reflog expire --expire=now --all && git gc --prune=now
  git log --all --oneline -- data/ML_CV_DL.pdf chroma/     # must print nothing
  ```
* If `master` **was** pushed before the purge, the mirror rewrite in step 3 already rewrote it;
  simply re-clone (and re-create `old-work` from the rewritten commit that corresponds to `746e4a2`
  if you still want that branch).

## 7. Option B: BFG Repo-Cleaner (alternative)

```bash
cd "$(mktemp -d)"
git clone --mirror https://github.com/Jaysharma2/RAG_based_Document_Querying.git
java -jar bfg.jar --delete-files ML_CV_DL.pdf --delete-folders chroma RAG_based_Document_Querying.git
cd RAG_based_Document_Querying.git
git reflog expire --expire=now --all && git gc --prune=now --aggressive
git log --all --oneline -- data/ML_CV_DL.pdf chroma/      # must print nothing
git push --force --mirror origin
```

BFG matches by **name** anywhere in the tree (any file called `ML_CV_DL.pdf`, any folder called
`chroma`), whereas filter-repo matches exact paths. Both are fine here. BFG's default "protect the
HEAD commit" behaviour is irrelevant because the files are already absent from HEAD. Then do
sections 4–6 as above.

## 8. Caveats (what a purge cannot undo)

* **Clones and forks** made before the purge keep the full history. GitHub Support can help with
  forks inside GitHub's network, but copies on other people's machines cannot be recalled.
* **Third-party archives** (e.g. Software Heritage, search-engine caches, code-search mirrors) may
  hold copies; each has its own removal process. `TODO(you):` check whether any exist.
* Rewriting history invalidates every commit hash: links to old commits, PR comments and any
  references in CVs/blogs to specific SHAs will break.
* Consider whether to inform the person whose CV it is (owner's decision).

---

**NOT EXECUTED — awaiting owner confirmation.** None of the commands above were run while preparing
this plan; the plan was written from the commit list (`git log --name-status`) only, without opening
the PDF or the database.
