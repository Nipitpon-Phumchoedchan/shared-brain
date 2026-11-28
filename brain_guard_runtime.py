"""Load the evidence policy around the core so core/UI updates cannot silently bypass it."""
from pathlib import Path
import http.server
import inspect
import json
import re
import threading
import subprocess
import sys
from urllib.parse import urlparse

import digest_guard as guard


def install(brain):
    if getattr(brain,'_guard_runtime_installed',False):
        return
    brain._guard_runtime_installed=True
    brain.digest_guard=guard
    brain._DB_LOCK=threading.RLock()
    def spawn_guarded_service(self):
        exe=Path(sys.executable)
        pythonw=exe.with_name('pythonw.exe')
        kwargs={'stdin':subprocess.DEVNULL,'stdout':subprocess.DEVNULL,'stderr':subprocess.DEVNULL,'close_fds':True}
        if sys.platform=='win32':kwargs['creationflags']=0x00000008|0x00000200|0x08000000
        subprocess.Popen([str(pythonw if pythonw.exists() else exe),str(Path(__file__).with_name('brain_guard_service.py')),'ui','--service','--no-browser'],**kwargs)
    brain.Embedder._spawn_service=spawn_guarded_service
    migrate=brain.migrate
    def guarded_migrate(con):
        migrate(con);guard.ensure_tables(con)
    brain.migrate=guarded_migrate
    if brain._DB is not None:
        guard.ensure_tables(brain.db())

    original_remember=brain.remember
    accepts_flag='deduplicate_similar' in inspect.signature(original_remember).parameters
    def remember(*args,**kwargs):
        similar=kwargs.pop('deduplicate_similar',True)
        src=kwargs.get('source') or (args[6] if len(args)>6 else None) or brain.AGENT
        if str(src).startswith(('local:','digest:local:','local-agent')):
            return {'ok':False,'error':'automatic memory writes require a literal verified source statement'}
        if accepts_flag:
            return original_remember(*args,**kwargs,deduplicate_similar=similar)
        with brain._DB_LOCK:
            threshold=brain.DUP_THRESHOLD
            try:
                if not similar:brain.DUP_THRESHOLD=float('inf')
                return original_remember(*args,**kwargs)
            finally:
                brain.DUP_THRESHOLD=threshold
    brain.remember=remember

    original_learn=brain.learn
    def learn(lesson,when=None,project=None,evidence=None,confirm_id=None,importance=4):
        if str(brain.AGENT).startswith(('local:','digest:local:','local-agent')):
            return {'ok':False,'error':'local model cannot confirm or reinforce its own inference'}
        if confirm_id is not None:
            return original_learn(lesson,when,project,evidence,confirm_id,importance)
        text=lesson.strip()
        if when:text=f'เมื่อ {when.strip()}: {text}'
        with brain._DB_LOCK:
            row=brain.db().execute("SELECT id FROM memories WHERE hash=? AND scope=? AND type='lesson' AND status='active'",(brain.text_hash(text),brain.scope_of(project))).fetchone()
            if row:
                return original_learn(text,project=project,evidence=evidence,confirm_id=row['id'],importance=importance)
            res=brain.remember(text,'lesson',project,importance,deduplicate_similar=False)
            if res.get('ok'):
                brain.db().execute("UPDATE memories SET type='lesson',tier='learned',confidence=COALESCE(confidence,0.6),note=? WHERE id=?",('Explicit lesson; '+str(evidence or ''),res['id']));brain.db().commit()
            return res
    brain.learn=learn

    original_digest=brain.digest
    def digest(*args,**kwargs):
        if not str(brain.AGENT).startswith(('local:','digest:local:','local-agent')) and kwargs.get('agent')!='file':
            return original_digest(*args,**kwargs)
        bound=inspect.signature(original_digest).bind_partial(*args,**kwargs);v=bound.arguments
        sid=v['conversation_id'];ag=v.get('agent')
        rows=brain.db().execute('SELECT * FROM turns WHERE session_id=?'+(' AND agent=?' if ag else '')+' ORDER BY turn_index',(sid,ag) if ag else (sid,)).fetchall()
        if not rows:return {'ok':False,'error':'source conversation not found'}
        ag=ag or rows[-1]['agent']
        out={k:v.get(k) or [] for k in ('facts','decisions','todos','lessons','preferences')};out['summary']=v.get('summary','')
        return guard.persist(brain,agent=ag,sid=sid,through_turn=v.get('through_turn') if v.get('through_turn') is not None else rows[-1]['turn_index'],title=rows[-1]['title'] or sid,
                             output=out,sources=guard.sources_from_rows(rows,document=ag=='file'),document=ag=='file')
    brain.digest=digest

    # Trusted extension code executes in the core's namespace, like an installed plugin.
    # Document/model text is never executable code.
    workers=Path(__file__).with_name('guarded_workers.py')
    exec(compile(workers.read_text(encoding='utf-8'),str(workers),'exec'),brain.__dict__)
    original_thinker=brain.thinker_loop
    def thinker_loop():
        brain.THINKER['state']='กำลังเริ่มระบบ'
        return original_thinker()
    brain.thinker_loop=thinker_loop

    original_stats=brain.stats
    def stats():
        data=original_stats()
        data.update(auto_digest_policy_version=guard.VERSION,pending_auto_review=0,auto_digest_mode='automatic_strict')
        return data
    brain.stats=stats

    original_graph=brain.graph_data
    def graph_data(*args,**kwargs):
        data=original_graph(*args,**kwargs)
        nodes={n['id']:n for n in data['nodes']};links={(e['s'],e['t'],e['k']) for e in data['edges']}
        with brain._DB_LOCK:
            rows=brain.db().execute("SELECT me.memory_id,me.entity FROM memory_entities me JOIN memories m ON m.id=me.memory_id WHERE m.status IN ('active','candidate')").fetchall()
        for row in rows:
            mid=f"m{row['memory_id']}";name=row['entity'];eid='e:'+name
            if mid not in nodes:continue
            if eid not in nodes:
                n={'id':eid,'kind':'entity','type':'entity','scope':'global','tier':'core','label':name,'text':name,'imp':4}
                nodes[eid]=n;data['nodes'].append(n)
            key=(eid,mid,'scope' if name==nodes[mid]['scope'] else 'entity')
            if key not in links:
                data['edges'].append({'s':eid,'t':mid,'k':key[2],'w':0.7,'label':'about'});links.add(key)
        for n in data['nodes']:
            if n.get('kind')=='conv' and n.get('text') and not str(n['text']).startswith(('ข้อความต้นทาง','[สรุปเดิม')):
                n['text']='[สรุปอัตโนมัติยังไม่ตรวจยืนยัน — ตรวจข้อความต้นทางก่อนใช้]\n'+n['text']
        return data
    brain.graph_data=graph_data

    original_recent=brain.recent_conversations
    def recent(*args,**kwargs):
        rows=original_recent(*args,**kwargs)
        for row in rows:
            if row.get('summary') and not row['summary'].startswith(('ข้อความต้นทาง','[สรุปเดิม')):
                row['summary']='[สรุปอัตโนมัติยังไม่ตรวจยืนยัน] '+row['summary']
        return rows
    brain.recent_conversations=recent

    OriginalServer=http.server.ThreadingHTTPServer
    class GuardedServer(OriginalServer):
        def __init__(self,address,handler,*args,**kwargs):
            class GuardedHandler(handler):
                def _send(self,body,ctype='application/json'):
                    if ctype.startswith('text/html') and isinstance(body,str):
                        body=re.sub(r'<a\b[^>]*href=["\']/review["\'][^>]*>.*?</a>','',body,flags=re.S)
                    return super()._send(body,ctype)
                def do_GET(self):
                    path=urlparse(self.path).path
                    if path=='/api/investigations':
                        import knowledge_resolver
                        return self._send(json.dumps(knowledge_resolver.list_items(brain),ensure_ascii=False))
                    if path=='/review':
                        self.send_response(303);self.send_header('Location','/graph');self.end_headers();return
                    if path=='/api/review':
                        self.send_response(410);self.end_headers();return
                    return super().do_GET()
                def do_POST(self):
                    if urlparse(self.path).path=='/api/review':
                        self.send_response(410);self.end_headers();return
                    return super().do_POST()
            super().__init__(address,GuardedHandler,*args,**kwargs)
    http.server.ThreadingHTTPServer=GuardedServer


    import knowledge_resolver
    knowledge_resolver.install(brain)
