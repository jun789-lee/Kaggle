#!/usr/bin/env python3
"""
kaggle_scraper.py — Kaggle 대회 정보 수집 스크립트

Usage:
    cd "march-mania-2026 (2026.03.21)"
    python3 kaggle_scraper.py march-machine-learning-mania-2026 --year 2026

결과물:
    Reference/<year>/Code/    01~05_<title>.md  (Public Score 상위 5)
                              eda_<title>.ipynb (EDA 상위 1, Votes 기준)
    Reference/<year>/discussion/  01~05_<title>.md  (Votes 상위 5)
    Reference/<year>/overview.md
    Reference/<year>/rules.md
"""

import os
import re
import argparse
import tempfile
from pathlib import Path
from datetime import datetime

import requests
import nbformat
import nbformat.v4

try:
    import html2text as _html2text
    _H2T = _html2text.HTML2Text()
    _H2T.ignore_links = False
    _H2T.body_width = 0
    _HTML2TEXT_OK = True
except ImportError:
    _HTML2TEXT_OK = False


# ── 유틸리티 ──────────────────────────────────────────────────────────────────

def sanitize(title: str, max_len: int = 60) -> str:
    s = re.sub(r'[^\w\s\-]', '', title).strip()
    s = re.sub(r'\s+', '_', s)
    return s[:max_len]


def html_to_md(html: str) -> str:
    if not html:
        return ''
    if _HTML2TEXT_OK:
        return _H2T.handle(html).strip()
    return re.sub(r'<[^>]+>', '', html).strip()


def fmt_date(raw) -> str:
    if not raw:
        return 'N/A'
    raw_str = str(raw)
    for fmt in ('%Y-%m-%dT%H:%M:%SZ', '%Y-%m-%dT%H:%M:%S', '%Y-%m-%d'):
        try:
            return datetime.strptime(raw_str[:19], fmt[:len(raw_str[:19])]).strftime('%Y-%m-%d')
        except ValueError:
            continue
    return raw_str[:10]


def ipynb_to_md(nb) -> str:
    parts = []
    for cell in nb.cells:
        if cell.cell_type == 'markdown':
            src = cell.source.strip()
            if src:
                parts.append(src)
        elif cell.cell_type == 'code':
            src = cell.source.strip()
            if src:
                parts.append(f"```python\n{src}\n```")
    return '\n\n'.join(parts)


# ── 인증 및 초기화 ─────────────────────────────────────────────────────────────

def setup_api():
    """../configure/kaggle.json 또는 ~/.kaggle/kaggle.json 으로 인증"""
    # 스크립트가 configure/ 안에 있으므로 같은 폴더에서 kaggle.json 탐색
    script_dir = Path(__file__).parent
    if (script_dir / 'kaggle.json').exists():
        os.environ.setdefault('KAGGLE_CONFIG_DIR', str(script_dir))

    from kaggle.api.kaggle_api_extended import KaggleApi
    api = KaggleApi()
    api.authenticate()
    return api


def get_competition(api, slug: str):
    """대회 객체 반환 (title, id, description, deadline, evaluation_metric)"""
    try:
        result = api.competitions_list(search=slug)
        comps = result.competitions
        for c in comps:
            ref = getattr(c, 'ref', '') or ''
            if ref.rstrip('/').split('/')[-1] == slug:
                return c
        if comps:
            return comps[0]
    except Exception as e:
        print(f"  [경고] 대회 정보 조회 실패: {e}")
    return None


def get_actual_slug(comp, fallback: str) -> str:
    """comp.ref에서 실제 URL slug 추출 (kernels_list 등 완전일치 필요 시 사용)"""
    ref = getattr(comp, 'ref', '') or ''
    s = ref.rstrip('/').split('/')[-1]
    return s if s else fallback


# ── 1. Code Tab — Top 5 by Public Score ───────────────────────────────────────

def fetch_top_kernels(api, slug: str, out_dir: Path, n: int = 5):
    print(f"\n[1/5] Code Tab — Public Score 상위 {n}개")
    out_dir.mkdir(parents=True, exist_ok=True)

    try:
        kernels = list(api.kernels_list(competition=slug, sort_by='scoreDescending', page_size=n))
    except Exception as e:
        print(f"  [경고] 노트북 목록 조회 실패: {e}")
        return

    if not kernels:
        print("  [경고] 결과 없음")
        return

    for rank, k in enumerate(kernels, 1):
        title  = getattr(k, 'title', k.ref)
        author = getattr(k, 'author', 'unknown')
        votes  = getattr(k, 'totalVotes', 0)
        run_t  = getattr(k, 'lastRunTime', '')
        date_s = fmt_date(run_t) if run_t else 'N/A'
        ref    = k.ref
        url    = f"https://www.kaggle.com/code/{ref}"
        score  = _kernel_score(api, ref)

        print(f"  [{rank}/{n}] {title}")
        body = _pull_kernel_md(api, ref)

        header = (
            f"# {title}\n\n"
            f"- **작성자**: {author}\n"
            f"- **작성일**: {date_s}\n"
            f"- **추천수**: {votes}\n"
            f"- **Public Score**: {score}\n"
            f"- **원본 URL**: {url}\n\n"
            f"---\n\n"
        )
        footer = "\n\n---\n\n## 댓글\n\n수집 불가 (Kaggle 공식 API가 댓글 조회를 미지원)\n"

        fname = f"{rank:02d}_{sanitize(title)}.md"
        (out_dir / fname).write_text(header + body + footer, encoding='utf-8')
        print(f"      → {out_dir / fname}")


def _kernel_score(api, ref: str) -> str:
    """커널의 Public Score 조회 (SDK 내부 세션 재사용)"""
    parts = ref.split('/')
    if len(parts) != 2:
        return 'N/A'
    try:
        with api.build_kaggle_client() as kaggle:
            sess = kaggle._http_client._session
            r = sess.get(
                f"https://www.kaggle.com/api/v1/kernels/{parts[0]}/{parts[1]}",
                timeout=15,
            )
            if r.ok:
                data = r.json()
                score = data.get('bestPublicScore')
                if score is not None:
                    return str(score)
    except Exception:
        pass
    return 'N/A'


def _pull_kernel_md(api, ref: str) -> str:
    """커널 다운로드 후 마크다운 변환"""
    with tempfile.TemporaryDirectory() as tmp:
        try:
            api.kernels_pull(ref, path=tmp, quiet=True)
        except Exception as e:
            return f"*다운로드 실패: {e}*"

        tmp_p = Path(tmp)
        ipynb = list(tmp_p.glob('*.ipynb'))
        pys   = list(tmp_p.glob('*.py'))

        if ipynb:
            try:
                nb = nbformat.read(str(ipynb[0]), as_version=4)
                return ipynb_to_md(nb)
            except Exception as e:
                return f"*파싱 실패: {e}*"
        elif pys:
            src = pys[0].read_text(encoding='utf-8', errors='replace')
            return f"```python\n{src}\n```"
        else:
            return "*노트북 파일을 찾을 수 없습니다.*"


# ── 2. Discussion Tab — Top 5 by Votes ────────────────────────────────────────

def fetch_top_discussions(api, slug: str, out_dir: Path, n: int = 5, comp_id=None):
    print(f"\n[2/5] Discussion Tab — Votes 상위 {n}개")
    out_dir.mkdir(parents=True, exist_ok=True)

    try:
        sdk_docs = _search_discussions_sdk(api, slug, n * 3)
    except Exception as e:
        print(f"  [경고] 토론 검색 실패: {e}")
        return

    if not sdk_docs:
        print("  [경고] 결과 없음")
        return

    # kagglesdk search는 캐시된 vote count를 반환 (실시간 보정 불가 — Kaggle 공개 API 미지원)
    docs_sorted = sorted(sdk_docs, key=lambda d: getattr(d, 'votes', 0), reverse=True)[:n]

    for rank, d in enumerate(docs_sorted, 1):
        title  = d.title or f'Discussion_{d.id}'
        votes  = getattr(d, 'votes', 0)
        date_s = fmt_date(d.create_time) if d.create_time else 'N/A'
        disc   = d.discussion_document
        owner  = d.owner_user
        author = owner.display_name if (owner and hasattr(owner, 'display_name')) else 'unknown'
        body   = ''
        if disc:
            body = disc.message_markdown or disc.message_stripped or ''
        url = f"https://www.kaggle.com/competitions/{slug}/discussion/{d.id}"
        print(f"  [{rank}/{n}] [{votes}v] {title}")
        header = (
            f"# {title}\n\n"
            f"- **작성자**: {author}\n"
            f"- **작성일**: {date_s}\n"
            f"- **추천수**: {votes}\n"
            f"- **원본 URL**: {url}\n\n"
            f"---\n\n"
        )
        fname = f"{rank:02d}_{sanitize(title)}.md"
        (out_dir / fname).write_text(header + (body or '*본문을 가져올 수 없습니다.*'), encoding='utf-8')
        print(f"      → {out_dir / fname}")




def _search_discussions_sdk(api, slug: str, page_size: int = 15):
    """kagglesdk search API로 대회 Discussion(TOPIC) 목록 조회 (fallback)"""
    from kagglesdk.search.types.search_api_service import (
        ListEntitiesRequest, ListEntitiesFilters,
        ApiSearchDiscussionsFilters, DocumentType,
    )
    from kagglesdk.discussions.types.search_discussions import SearchDiscussionsSourceType

    filters = ListEntitiesFilters()
    filters.query = slug
    disc_filter = ApiSearchDiscussionsFilters()
    disc_filter.source_type = SearchDiscussionsSourceType.SEARCH_DISCUSSIONS_SOURCE_TYPE_COMPETITION
    filters.discussion_filters = disc_filter
    filters.document_types = [DocumentType.TOPIC]

    req = ListEntitiesRequest()
    req.filters = filters
    req.page_size = page_size

    with api.build_kaggle_client() as kaggle:
        resp = kaggle.search.search_api_client.list_entities(req)
        return resp.documents or []


# ── 3. Overview ────────────────────────────────────────────────────────────────

def fetch_overview(comp, slug: str, out_path: Path):
    print(f"\n[3/5] Overview")
    if comp is None:
        out_path.write_text(
            f"# Overview\n\n- **원본 URL**: https://www.kaggle.com/competitions/{slug}/overview\n\n"
            f"---\n\n*대회 정보를 가져올 수 없습니다.*\n",
            encoding='utf-8',
        )
        print(f"  → {out_path} (폴백)")
        return

    title    = getattr(comp, 'title', slug)
    desc     = getattr(comp, 'description', '') or ''
    deadline = getattr(comp, 'deadline', 'N/A')
    metric   = getattr(comp, 'evaluation_metric', 'N/A')
    desc_md  = html_to_md(desc) or '*내용 없음*'

    content = (
        f"# {title} — Overview\n\n"
        f"- **마감일**: {deadline}\n"
        f"- **평가 지표**: {metric}\n"
        f"- **원본 URL**: https://www.kaggle.com/competitions/{slug}/overview\n\n"
        f"---\n\n"
        f"{desc_md}\n"
    )
    out_path.write_text(content, encoding='utf-8')
    print(f"  → {out_path}")


# ── 4. Rules ───────────────────────────────────────────────────────────────────

def fetch_rules(comp, slug: str, out_path: Path):
    print(f"\n[4/5] Rules")
    title = getattr(comp, 'title', slug) if comp else slug
    url = f"https://www.kaggle.com/competitions/{slug}/rules"

    content = (
        f"# {title} — Rules\n\n"
        f"- **원본 URL**: {url}\n\n"
        f"---\n\n"
        f"*Kaggle API는 Rules 전문을 별도로 제공하지 않습니다.*\n\n"
        f"원본 페이지를 직접 확인하세요: {url}\n"
    )
    out_path.write_text(content, encoding='utf-8')
    print(f"  → {out_path}")


# ── 5. EDA Top 1 by Votes ─────────────────────────────────────────────────────

def fetch_eda_notebook(api, slug: str, out_dir: Path):
    print(f"\n[5/5] EDA Top 1 by Votes")
    out_dir.mkdir(parents=True, exist_ok=True)

    try:
        kernels = list(api.kernels_list(
            competition=slug, search='EDA', sort_by='voteCount', page_size=1
        ))
    except Exception as e:
        print(f"  [경고] 조회 실패: {e}")
        return

    if not kernels:
        print("  [경고] EDA 노트북 없음")
        return

    k      = kernels[0]
    title  = getattr(k, 'title', k.ref)
    author = getattr(k, 'author', 'unknown')
    votes  = getattr(k, 'totalVotes', 0)
    run_t  = getattr(k, 'lastRunTime', '')
    date_s = fmt_date(run_t) if run_t else 'N/A'
    ref    = k.ref
    url    = f"https://www.kaggle.com/code/{ref}"

    print(f"  {title} [{votes}v]")

    with tempfile.TemporaryDirectory() as tmp:
        try:
            api.kernels_pull(ref, path=tmp, quiet=True)
        except Exception as e:
            print(f"  [경고] 다운로드 실패: {e}")
            return

        ipynb_files = list(Path(tmp).glob('*.ipynb'))
        if not ipynb_files:
            print("  [경고] .ipynb 파일 없음")
            return

        nb = nbformat.read(str(ipynb_files[0]), as_version=4)
        meta_cell = nbformat.v4.new_markdown_cell(
            f"# {title}\n\n"
            f"- **작성자**: {author}\n"
            f"- **작성일**: {date_s}\n"
            f"- **추천수**: {votes}\n"
            f"- **원본 URL**: {url}\n"
        )
        nb.cells.insert(0, meta_cell)

        out_fname = f"eda_{sanitize(title)}.ipynb"
        out_path  = out_dir / out_fname
        nbformat.write(nb, str(out_path))
        print(f"  → {out_path}")


# ── 메인 ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description='Kaggle 대회 정보 수집 스크립트')
    parser.add_argument('slug', help='Kaggle 대회 슬러그 (예: march-machine-learning-mania-2026)')
    parser.add_argument('--year', default=str(datetime.now().year),
                        help='Reference 하위 폴더 연도 (기본: 현재 연도)')
    args = parser.parse_args()

    slug     = args.slug
    year     = args.year
    base     = Path.cwd() / 'Reference' / year
    code_dir = base / 'Code'
    disc_dir = base / 'discussion'

    print(f"\nKaggle 스크래퍼 시작")
    print(f"  대회  : {slug}")
    print(f"  출력  : {base}\n")

    api  = setup_api()

    print("대회 정보 조회 중...")
    comp = get_competition(api, slug)
    if comp:
        actual_slug = get_actual_slug(comp, slug)
        print(f"  {comp.title} (ID: {comp.id})")
        if actual_slug != slug:
            print(f"  [정보] 실제 URL slug: {actual_slug} (입력: {slug})")
    else:
        actual_slug = slug
        print("  [경고] 대회 정보를 찾지 못했습니다.")

    fetch_top_kernels(api, actual_slug, code_dir)
    fetch_top_discussions(api, actual_slug, disc_dir)
    fetch_overview(comp, slug, base / 'overview.md')
    fetch_rules(comp, slug, base / 'rules.md')
    fetch_eda_notebook(api, actual_slug, code_dir)

    print(f"\n완료! → {base}\n")


if __name__ == '__main__':
    main()
