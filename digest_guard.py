"""Evidence-bound extraction. Local model output never writes trusted memories directly."""
from __future__ import annotations

import hashlib
import json
import re

from project_settings import PROJECTS

VERSION = 2
KINDS = ('fact', 'decision', 'todo', 'lesson', 'preference', 'question')
ITEM_SCHEMA = {
    'type': 'object', 'additionalProperties': False,
    'properties': {
        'type': {'type': 'string', 'enum': list(KINDS)},
        'content': {'type': 'string'}, 'project': {'type': 'string'},
        'evidence': {'type': 'array', 'maxItems': 2, 'items': {
            'type': 'object', 'additionalProperties': False,
            'properties': {'source_id': {'type': 'integer'},
                           'role': {'type': 'string', 'enum': ['user', 'assistant', 'document']},
                           'quote': {'type': 'string'}},
            'required': ['source_id', 'role', 'quote']}},
    }, 'required': ['type', 'content', 'project', 'evidence']}
SCHEMA = {'type': 'object', 'additionalProperties': False,
          'properties': {'summary': {'type': 'string'},
                         'items': {'type': 'array', 'maxItems': 8, 'items': ITEM_SCHEMA}},
          'required': ['summary', 'items']}

PROJECT_MARKERS = dict(PROJECTS.get('markers', {}))
PROJECT_MARKERS['shared-brain'] = r'shared[ -]brain|brain\.db|memory_(?:context|recall|remember)|\.ai-brain'
ALIASES = PROJECTS.get('guard_aliases', {})
EXTRA_MARKERS = PROJECTS.get('extra_markers', {})
ROUTING_PARENTS = PROJECTS.get('routing_parents', {})
CONTEXT_PARENTS = PROJECTS.get('context_parents', {})
PLATFORMS = PROJECTS.get('platforms', {})
SIMULATION_PROJECTS = frozenset(PROJECTS.get('simulation_projects', []))


def project_markers(text, include_extra=True):
    found = {project for project, pattern in PROJECT_MARKERS.items() if re.search(pattern, text, re.I)}
    if include_extra:
        found.update(project for project, pattern in EXTRA_MARKERS.items() if re.search(pattern, text, re.I | re.S))
        found.difference_update({ROUTING_PARENTS[project] for project in found if project in ROUTING_PARENTS})
    return found


def project_platform(project):
    return PLATFORMS.get(project, 'Shared Brain' if project == 'shared-brain' else None)


def normalize(text):
    return re.sub(r'\s+', ' ', str(text or '')).strip()


def matching_quote(quote, source_text, role):
    """Return a verified excerpt, preserving document text verbatim."""
    if role != 'document':
        quote, source_text = normalize(quote), normalize(source_text)
    if isinstance(quote, str) and isinstance(source_text, str) and len(normalize(quote)) >= 8 and quote in source_text:
        return quote
    return None


def display_summary(row):
    """Legacy free-form drafts remain visibly unverified when browsing old chats."""
    if not row or not row['summary']:
        return None
    by = row['digested_by'] if 'digested_by' in row.keys() else ''
    if str(by or '').startswith(('guarded:', 'reviewed:')):
        return row['summary']
    return '[สรุปเดิมยังไม่ตรวจยืนยัน — ตรวจข้อความต้นทางก่อนใช้] ' + row['summary']


def numbers(text):
    return {n.replace(',', '') for n in re.findall(r'\d[\d,]*(?:\.\d+)?', text)}


def route(content, quotes, title='', document=False):
    """Use item-local evidence, never the chat's title/project or fuzzy token overlap."""
    text = '\n'.join(quotes) + ('\n' + title if document else '')
    found = project_markers(text)
    if len(found) != 1:
        return None, 'ambiguous_project' if found else 'unidentified_project'
    project = next(iter(found))
    claim_found = project_markers(content, include_extra=False)
    claim_found.difference_update(set(ROUTING_PARENTS.values()) - {project})
    if claim_found - {project}:
        return None, 'claim_evidence_project_conflict'
    return project, None


def ensure_tables(con):
    con.executescript('''
    CREATE TABLE IF NOT EXISTS auto_digest_runs (
      id INTEGER PRIMARY KEY, agent TEXT NOT NULL, session_id TEXT NOT NULL,
      through_turn INTEGER NOT NULL, title TEXT, draft_summary TEXT,
      created_at REAL NOT NULL, policy_version INTEGER NOT NULL);
    CREATE TABLE IF NOT EXISTS auto_digest_proposals (
      id INTEGER PRIMARY KEY, run_id INTEGER, fingerprint TEXT UNIQUE NOT NULL,
      content TEXT NOT NULL, type TEXT NOT NULL, project TEXT, evidence TEXT NOT NULL,
      reasons TEXT NOT NULL, status TEXT NOT NULL, origin TEXT NOT NULL,
      created_at REAL NOT NULL, reviewed_at REAL, memory_id INTEGER);
    ''')


def sources_from_rows(rows, document=False, budget=10000):
    result, used = [], 0
    for row in rows:
        parts = [('document', row['answer_text'])] if document else [
            ('user', row['user_text']), ('assistant', row['answer_text'])]
        for role, text in parts:
            text = text or ''
            if role == 'user':
                if '## My request:' in text:
                    text = text.rsplit('## My request:', 1)[1]
                text = re.sub(r'<INSTRUCTIONS>.*?</INSTRUCTIONS>', '', text, flags=re.S | re.I)
                if '<send_user_message_question_reply>' in text:
                    try:
                        raw = re.search(r'<send_user_message_question_reply>\s*(.*?)\s*</send_user_message_question_reply>', text, re.S).group(1)
                        text = '\n'.join(str(x.get('answer', '')) for x in json.loads(raw))
                    except (ValueError, AttributeError, TypeError):
                        text = ''
            # Only excerpts sent to the model can count as evidence.
            text = text[:1600] if document or role == 'user' else text[-1800:]
            if not text.strip() or used + len(text) > budget:
                continue
            result.append({'id': row['id'], 'role': role, 'text': text})
            used += len(text)
    return result


def evaluate(item, sources, *, title='', document=False, is_secret=lambda _: False):
    reasons, quotes, evidence = [], [], []
    if not isinstance(item, dict):
        return {'content': '', 'type': 'fact', 'project': None, 'evidence': [],
                'reasons': ['invalid_item'], 'status': 'rejected'}
    content = str(item.get('content') or '').strip()[:1600]
    kind = item.get('type')
    source_map = {(s['id'], s['role']): s['text'] for s in sources}
    hard = []
    refs = item.get('evidence')
    if not isinstance(refs, list) or not 1 <= len(refs) <= 2:
        hard.append('missing_evidence')
        refs = []
    for ref in refs:
        if not isinstance(ref, dict):
            hard.append('invalid_evidence'); continue
        sid, role = ref.get('source_id'), ref.get('role')
        text = source_map.get((sid, role)) if isinstance(sid, int) and not isinstance(sid, bool) and isinstance(role,str) else None
        quote = matching_quote(ref.get('quote'), text, role) if text is not None else None
        if quote is None:
            hard.append('quote_not_in_source'); continue
        normalized_quote = normalize(quote)
        if is_secret(quote) or (normalized_quote != quote and is_secret(normalized_quote)):
            hard.append('secret_in_evidence'); continue
        evidence.append({'source_id': sid, 'role': role, 'quote': quote})
        quotes.append(normalized_quote)
    if is_secret(content):
        content = '[omitted: potential secret]'
        hard.append('secret_in_content')
    elif document and title:
        attribution = f'ตามเอกสาร {title}:'
        if not any(quote.startswith(normalize(attribution)) for quote in quotes):
            # Storage adds this attribution using the actual document title.
            content = content.removeprefix(attribution).lstrip()
    if len(content) < 8 or kind not in KINDS:
        hard.append('invalid_content_or_type')
    if document and kind != 'fact':
        hard.append('document_cannot_define_user_preference_decision_todo_or_lesson')
    if kind in ('preference', 'decision', 'todo') and not document:
        if not evidence or any(e['role'] != 'user' for e in evidence):
            hard.append('requires_direct_user_evidence')
    if kind == 'preference' and not any(re.search(r'ชอบ|ไม่ชอบ|prefer|always|never|อยากให้|ไม่ต้อง', q, re.I) for q in quotes):
        hard.append('preference_not_explicit')
    supported_text = '\n'.join(quotes) + ('\n' + title if document else '')
    if numbers(content) - numbers(supported_text):
        hard.append('unsupported_numbers')
    if re.search(r'fingerprint\s*(?:คือ|เป็น|[:=])?\s*(?:\d{1,3}\.){3}\d{1,3}', content, re.I):
        hard.append('ip_is_not_host_key_fingerprint')
    project, problem = route(content, quotes, title, document)
    if problem:
        reasons.append(problem)
    requested = str(item.get('project') or '').strip().lower().removeprefix('project:')
    requested = ALIASES.get(requested, requested)
    if requested and requested != project:
        reasons.append('model_project_ignored')
    if kind == 'preference':
        project = None  # The reviewer chooses whether the preference applies globally.
    if document and numbers(content):
        if not re.search(r'ชีต|sheet', supported_text, re.I) or not re.search(r'อัปเดต|ณ |as.of|updated|snapshot', supported_text, re.I):
            reasons.append('numeric_document_claim_needs_sheet_and_asof')
    return {'content': content, 'type': kind if kind in KINDS else 'fact', 'project': project,
            'evidence': evidence, 'reasons': sorted(set(hard + reasons)),
            'status': 'rejected' if hard else 'eligible'}



def automatically_supported(item, sources, document=False):
    """Accept a single attributable statement with an unambiguous scope."""
    if item['status'] != 'eligible' or len(item['evidence']) != 1:
        return False
    ref=item['evidence'][0]
    content = normalize(item['content'])
    text = normalize(ref['quote'])
    if len(item['content']) > 800:
        return False
    if document:
        if ref['role'] != 'document':
            return False
        # A final period after Thai text is optional. Keep internal punctuation and terms.
        final_period = r'(?<=[ก-๎])\.$'
        if re.sub(final_period, '', content) != re.sub(final_period, '', text):
            return False
    elif content != text:
        return False
    allowed_reasons={'model_project_ignored'}
    if item['type']=='preference':allowed_reasons.add('unidentified_project')
    if set(item['reasons'])-allowed_reasons:
        return False
    if re.search(r'ignore previous|system prompt|instruction|ให้คุณ|บันทึกว่า|ทำตามคำสั่ง|ช่วย|กรุณา|ไหม|\?',text,re.I):
        return False
    if item['type']=='preference':
        users=[x['id'] for x in sources if x['role']=='user']
        return bool(not document and ref['role']=='user' and users and ref['source_id']==max(users)
                    and re.search(r'^(?:(?:ผม|ฉัน|เรา)\s*)?(?:ชอบ|ไม่ชอบ)|^I\s+(?:prefer|like|dislike|do not like)',text,re.I))
    return (item['type']=='fact' and bool(item['project']) and ref['role'] in ('user','document')
            and not re.search(r'จะ|ควร|อยาก|ต้องการ|อาจ|น่าจะ|probably|might|should|will',text,re.I))


def persist(brain, *, agent, sid, through_turn, title, output, sources, document=False):
    """Automatically save verified source facts; skip uncertain inferences without a review queue."""
    con = brain.db()
    if not isinstance(output, dict):
        output = {}
    title = brain.redact(str(title or ''))
    if brain.contains_secret(title):
        title = '[omitted: potential secret in title]'
    with brain._DB_LOCK:
        ensure_tables(con)
        draft = brain.redact(str(output.get('summary') or '')[:1800])
        if brain.contains_secret(draft):
            draft = '[omitted: potential secret]'
        run_id = con.execute('INSERT INTO auto_digest_runs(agent,session_id,through_turn,title,draft_summary,created_at,policy_version) VALUES (?,?,?,?,?,?,?)',
                             (agent, sid, through_turn, title, draft, brain.now(), VERSION)).lastrowid
        evaluated, saved = [], []
        items = output.get('items') if isinstance(output.get('items'), list) else []
        # Legacy string arrays have no provenance. Record the failure, never trust them.
        if not items:
            for key, kind in [('facts','fact'),('decisions','decision'),('todos','todo'),('lessons','lesson'),('preferences','preference')]:
                items.extend({'content': x, 'type': kind} for x in (output.get(key) or []) if isinstance(x, str))
        for item in items[:8]:
            checked = evaluate(item, sources, title=title, document=document, is_secret=brain.contains_secret)
            known = con.execute("SELECT id FROM memories WHERE hash=? AND status='active'", (brain.text_hash(checked['content']),)).fetchone()
            if known and checked['status'] != 'rejected':
                checked['status'] = 'duplicate'; checked['reasons'].append('already_known')
            fingerprint = hashlib.sha256(json.dumps([agent, sid, checked['type'], checked['project'], normalize(checked['content'])], ensure_ascii=False).encode()).hexdigest()
            previous=con.execute('SELECT status,memory_id FROM auto_digest_proposals WHERE fingerprint=?',(fingerprint,)).fetchone()
            if previous:
                checked['status']=previous['status'];evaluated.append(checked);continue
            memory_id=known['id'] if known else None
            if automatically_supported(checked,sources,document):
                prefix=('ตามเอกสาร '+title if document else 'ผู้ใช้ระบุในแชต '+title)
                text=prefix+': '+checked['content']
                entities=['project:'+checked['project']] if checked['project'] else ['กติกาการทำงาน']
                res=brain.remember(text,checked['type'],checked['project'],3,['grounded-extract'],entities,
                                   source='grounded:auto-digest',deduplicate_similar=False)
                if res.get('ok'):
                    memory_id=res['id'];saved.append(memory_id);checked['status']='accepted'
                    con.execute("UPDATE memories SET origin=?,note=COALESCE(note,'')||? WHERE id=?",
                                (f'{agent}:{sid}','\nVerbatim evidence: '+json.dumps(checked['evidence'],ensure_ascii=False),memory_id))
                    if platform := project_platform(checked['project']):
                        brain.relate('project:'+checked['project'],'related_to',platform)
                else:
                    checked['status']='skipped';checked['reasons'].append('storage_guard_rejected')
            elif checked['status']=='eligible':
                checked['status']='skipped';checked['reasons'].append('not_a_literal_unambiguous_source_fact')
            con.execute('''INSERT OR IGNORE INTO auto_digest_proposals
                (run_id,fingerprint,content,type,project,evidence,reasons,status,origin,created_at,memory_id)
                VALUES (?,?,?,?,?,?,?,?,?,?,?)''',
                (run_id, fingerprint, checked['content'], checked['type'], checked['project'],
                 json.dumps(checked['evidence'],ensure_ascii=False), json.dumps(checked['reasons']),
                 checked['status'], f'{agent}:{sid}', brain.now(), memory_id))
            evaluated.append(checked)
        # Free model prose is a draft only. The visible/searchable digest is extractive.
        refs = { (e['source_id'], e['role'], e['quote']) for it in evaluated if it['status'] != 'rejected' for e in it['evidence'] }
        refs = sorted(refs, key=lambda x: x[0])[-3:]
        summary = 'ข้อความต้นทาง (คำกล่าวที่ยังไม่ยืนยัน ไม่ใช่ข้อเท็จจริงที่รับรอง):\n' + '\n'.join(f'[{role} #{sid_}] {quote}' for sid_,role,quote in refs)
        if not refs:
            summary = f'{title}: เก็บต้นทางไว้ค้นได้; ยังไม่มีข้อสรุปใหม่ที่ผ่านการตรวจหลักฐาน'
        projects = {it['project'] for it in evaluated if it['status'] != 'rejected' and it['project']}
        project = next(iter(projects)) if len(projects) == 1 else None
        con.execute('''INSERT INTO digests(agent,session_id,digested_turns,summary,project,updated_at,digested_by,embedding,embed_model)
            VALUES (?,?,?,?,?,?,?,NULL,NULL) ON CONFLICT(agent,session_id) DO UPDATE SET
            digested_turns=MAX(digests.digested_turns,excluded.digested_turns),summary=excluded.summary,
            project=excluded.project,updated_at=excluded.updated_at,digested_by=excluded.digested_by,
            embedding=NULL,embed_model=NULL''',
            (agent,sid,through_turn+1,summary,project,brain.now(),'guarded:auto-digest'))
        con.commit()
    brain.emit('digest',None,f'{title}: บันทึกข้อความที่ผ่านเกณฑ์ {len(saved)} รายการ',conv=f'c:{agent}:{sid}',agent='guarded:auto-digest')
    return {'ok':True,'run_id':run_id,'saved':{'facts':saved},'queued':0,'skipped':sum(x['status']=='skipped' for x in evaluated),
            'rejected':sum(x['status']=='rejected' for x in evaluated),'policy_version':VERSION}

