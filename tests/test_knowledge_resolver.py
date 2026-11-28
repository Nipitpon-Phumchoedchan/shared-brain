import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import brain
from brain_guard_runtime import install
install(brain)
import digest_guard as guard
from project_fixture import ExampleProjects
import knowledge_resolver as resolver


class ResolutionTests(ExampleProjects, unittest.TestCase):
    def setUp(self):
        super().setUp()
        self.temp=tempfile.TemporaryDirectory()
        self.saved=(brain._DB,brain.DB_PATH,brain._embed_one)
        brain._DB=None;brain.DB_PATH=Path(self.temp.name)/'test.db'
        brain._embed_one=lambda *a,**k:np.array([1.,0.,0.,0.],dtype=np.float32)
        self.c=brain.db()
    def tearDown(self):
        brain._DB.close();brain._DB,brain.DB_PATH,brain._embed_one=self.saved;self.temp.cleanup()
    def run_item(self,text,proof,project='shared-brain',kind='fact'):
        src={'id':10,'role':'assistant','text':text}
        out={'summary':'model draft','items':[{'type':kind,'content':text,'project':project,'evidence':[{'source_id':10,'role':'assistant','quote':text}]}]}
        with patch.object(brain,'ollama_chat',return_value=json.dumps(proof,ensure_ascii=False)):
            return guard.persist(brain,agent='codex',sid='fixture',through_turn=0,title='Shared Brain',output=out,sources=[src])

    def test_unsupported_data_is_retained_and_linked_instead_of_skipped(self):
        result=self.run_item('DEMO FLEET ยังต้องหาข้อมูลรายละเอียดเพิ่มเติม',{'supported':False,'claim':'','project':'','evidence':[],'reason':'ไม่พบหลักฐาน'})
        self.assertEqual(result['skipped'],0)
        row=self.c.execute('SELECT * FROM knowledge_investigations').fetchone()
        self.assertEqual(row['status'],'needs_evidence');self.assertEqual(row['attempts'],1)
        self.assertGreater(row['next_retry'],brain.now())
        self.assertEqual(self.c.execute("SELECT count(*) FROM memories WHERE status='active'").fetchone()[0],0)
        graph=brain.graph_data();node=next(n for n in graph['nodes'] if n['id']=='e:investigation:1')
        self.assertIn('กำลังหาหลักฐาน',node['label'])
        self.assertTrue(any(e['t']=='e:project:demo-fleet' and e.get('label')=='possibly_about' for e in graph['edges']))

    def test_summarized_fact_resolves_using_independent_curated_context(self):
        text='SPRUCE Signal Check อยู่บนเซิร์ฟเวอร์ SPRUCE และใช้บริการ spruce-check.service'
        mid=brain.remember(text,project='spruce-website',source='codex')['id']
        proposed='SPRUCE Signal Check อยู่บนเครื่อง SPRUCE'
        proof={'supported':True,'claim':'SPRUCE Signal Check ใช้บริการ spruce-check.service บนเซิร์ฟเวอร์ SPRUCE','project':'shared-brain',
               'reason':'อ้างข้อมูลระบบที่ตรวจแล้ว','evidence':[{'source_id':-mid,'role':'memory','quote':text}]}
        result=self.run_item(proposed,proof)
        resolution=result['resolution_results'][0]
        self.assertEqual(resolution['status'],'resolved');self.assertEqual(resolution['project'],'spruce-check')
        new=self.c.execute('SELECT * FROM memories WHERE id=?',(resolution['memory_id'],)).fetchone()
        self.assertEqual(new['scope'],'project:spruce-check');self.assertIn('Context evidence:',new['note'])
        graph=brain.graph_data()
        self.assertTrue(any(e['s']=='e:investigation:1' and e['t']=='m'+str(new['id']) for e in graph['edges']))

    def test_assistant_claim_alone_does_not_certify_itself(self):
        text='DEMO FLEET มีข้อมูลที่ผู้ช่วยกล่าวไว้เท่านั้น'
        proof={'supported':True,'claim':text,'project':'demo-fleet','reason':'AI said so','evidence':[{'source_id':10,'role':'assistant','quote':text}]}
        out=self.run_item(text,proof)
        self.assertEqual(out['resolution_results'][0]['status'],'needs_evidence')
        self.assertIsNone(self.c.execute('SELECT memory_id FROM knowledge_investigations').fetchone()[0])

    def test_unsupported_numbers_remain_an_open_investigation(self):
        text='DEMO FLEET มีรถ 17 คัน'
        mid=brain.remember(text,project='demo-fleet',source='codex')['id']
        proof={'supported':True,'claim':'DEMO FLEET มีรถ 99 คัน','project':'demo-fleet','reason':'guess','evidence':[{'source_id':-mid,'role':'memory','quote':text}]}
        out=self.run_item('DEMO FLEET มีรถกี่คัน',proof)
        self.assertEqual(out['resolution_results'][0]['status'],'needs_evidence')
        self.assertEqual(self.c.execute("SELECT count(*) FROM memories WHERE content LIKE '%99%'").fetchone()[0],0)

    def test_an_unnamed_system_is_not_assigned_from_retrieval_similarity(self):
        fact='DEMO FLEET ใช้ระบบจัดรถรับส่งพนักงาน'
        mid=brain.remember(fact,project='demo-fleet',source='codex')['id']
        proof={'supported':True,'claim':fact,'project':'demo-fleet','reason':'similar','evidence':[{'source_id':-mid,'role':'memory','quote':fact}]}
        out=self.run_item('ระบบนี้เกี่ยวกับอะไรที่ยังต้องหาบริบท',proof)
        self.assertEqual(out['resolution_results'][0]['status'],'needs_evidence')

    def test_document_resolution_checks_and_preserves_verbatim_excerpt(self):
        quote = 'DEMO FLEET มี **ระบบจัดรถ**\nสำหรับพนักงาน'
        self.c.execute(
            "INSERT INTO turns(agent,session_id,turn_index,title,user_text,answer_text,ts,hash) "
            "VALUES ('file','fixture',0,'DEMO FLEET.pdf','',?,?,'document-evidence-fixture')",
            (quote, brain.now()),
        )
        sources = resolver.context_for(brain, {'origin': 'file:fixture', 'content': 'DEMO FLEET'})
        self.assertEqual(len(sources), 1)
        self.assertEqual(sources[0]['text'], quote)
        evidence = {'source_id': sources[0]['id'], 'role': 'document', 'quote': quote}
        proof = {'supported': True, 'claim': 'DEMO FLEET มีระบบจัดรถสำหรับพนักงาน',
                 'evidence': [evidence]}
        checked, reason = resolver.validate(proof, sources)
        self.assertIsNone(reason)
        self.assertEqual(checked['evidence'][0]['quote'], quote)

        evidence['quote'] = quote.replace('\n', ' ')
        checked, reason = resolver.validate(proof, sources)
        self.assertIsNone(checked)
        self.assertIn('ข้อความอ้างอิงไม่ตรงกับต้นทาง', reason)

    def test_sheets_cannot_be_swapped(self):
        quote='ชีตเดินรถเสร็จจริง รวม 2468 เที่ยว อัปเดต 10/02/2570'
        src={'id':1,'role':'document','text':quote,'sheet':'เดินรถเสร็จจริง'}
        output={'supported':True,'claim':'Acme ชีตยืนยันจัดรถแล้ว รวม 2468 เที่ยว อัปเดต 10/02/2570','project':'acme-shuttle',
                'reason':'wrong sheet','evidence':[{'source_id':1,'role':'document','quote':quote}]}
        valid,reason=resolver.validate(output,[src])
        self.assertIsNone(valid);self.assertIn('ชื่อชีต',reason)


    def test_question_cannot_be_counted_as_an_answered_fact(self):
        text='DEMO FLEET ส่งอีเมลหรือไม่?'
        src={'id':-1,'role':'memory','text':text,'project':'demo-fleet'}
        output={'supported':True,'claim':text,'project':'demo-fleet','reason':'not an answer','evidence':[{'source_id':-1,'role':'memory','quote':text}]}
        checked,reason=resolver.validate(output,[src],kind='question')
        self.assertIsNone(checked);self.assertIn('ยังเป็นคำถาม',reason)


    def test_handoff_questions_headings_and_plans_are_not_facts(self):
        legitimate = 'SPRUCE WEB ใช้บริการเว็บไซต์สำหรับแสดงบทความบริษัท'
        source = {'id': 11, 'role': 'user', 'text': legitimate}
        evidence = [{'source_id': 11, 'role': 'user', 'quote': legitimate}]
        for phrase in ('ใช้บริการไหน', 'สถานะทำเสร็จหรือยังค้าง', 'ผลทดสอบเวอร์ชันใหม่',
                       'ผลทดสอบเวอร์ชันใหม่สำหรับระบบจัดรถรับส่งพนักงาน',
                       'สร้างตารางบทความในฐานข้อมูล', 'ทดสอบระบบหลังสร้างตารางบทความ',
                       'ระบบจะสร้างตารางที่ใช้เก็บบทความในฐานข้อมูล'):
            with self.subTest(phrase=phrase):
                claim = f'spruce-website: {phrase}'
                checked, _ = resolver.validate({'supported': True, 'claim': claim, 'evidence': evidence}, [source])
                self.assertIsNone(checked)

    def test_question_cannot_serve_as_the_only_evidence_for_a_fact(self):
        quote = 'SPRUCE WEB ใช้บริการ Nginx อยู่หรือยัง'
        src = {'id': 11, 'role': 'user', 'text': quote}
        proof = {'supported': True, 'claim': 'SPRUCE WEB ใช้บริการ Nginx สำหรับเว็บไซต์',
                 'evidence': [{'source_id': 11, 'role': 'user', 'quote': quote}]}
        checked, reason = resolver.validate(proof, [src])
        self.assertIsNone(checked)
        self.assertIn('หลักฐาน', reason)

    def test_question_cannot_create_a_memory_even_with_an_independent_answer(self):
        answer = 'SPRUCE WEB ใช้บริการ Nginx สำหรับเว็บไซต์'
        source = {'id': 11, 'role': 'user', 'text': answer}
        proof = {'supported': True, 'claim': answer,
                 'evidence': [{'source_id': 11, 'role': 'user', 'quote': answer}]}
        checked, reason = resolver.validate(proof, [source], kind='question')
        self.assertIsNone(reason)
        self.assertEqual(checked['claim'], answer)

        output = {'items': [{'type': 'question', 'content': 'SPRUCE WEB ใช้บริการไหน',
                             'project': '', 'evidence': proof['evidence']}]}
        with patch.object(brain, 'ollama_chat', return_value=json.dumps(proof)):
            out = guard.persist(brain, agent='codex', sid='question-fixture', through_turn=0,
                                title='SPRUCE WEB', output=output, sources=[source])
        self.assertEqual(out['resolution_results'][0]['status'], 'needs_evidence')
        self.assertIsNone(out['resolution_results'][0]['memory_id'])
        self.assertEqual(self.c.execute('SELECT count(*) FROM memories').fetchone()[0], 0)

    def test_investigations_expire_after_seven_days_and_stay_closed(self):
        one_week = 7 * 24 * 60 * 60
        now = brain.now()
        unsupported = {'supported': False, 'claim': '', 'reason': 'no evidence', 'evidence': []}
        expiring = 'DEMO FLEET มีรายละเอียดระบบจัดรถที่ต้องตรวจเพิ่ม'
        young = 'DEMO FLEET ใช้ระบบจัดกะพนักงานสำหรับรอบเช้า'
        with patch.object(brain, 'now', return_value=now - one_week):
            old_id = self.run_item(expiring, unsupported)['investigations'][0]
        with patch.object(brain, 'now', return_value=now - one_week + 1):
            young_id = self.run_item(young, unsupported)['investigations'][0]
        self.c.execute('UPDATE knowledge_investigations SET next_retry=?', (now + 60,))
        self.c.commit()
        with patch.object(brain, 'now', return_value=now), patch.object(brain, 'pending_digests', return_value=[]):
            with patch.object(brain, 'ollama_chat') as model:
                self.assertFalse(brain.think_digest_one())
                model.assert_not_called()
            self.assertEqual(self.run_item(expiring, unsupported)['investigations'], [])

        expired = self.c.execute('SELECT * FROM knowledge_investigations WHERE id=?', (old_id,)).fetchone()
        proposal = self.c.execute('SELECT status, reviewed_at FROM auto_digest_proposals WHERE id=?',
                                  (expired['proposal_id'],)).fetchone()
        self.assertEqual((expired['status'], expired['next_retry'], expired['attempts']), ('unresolved', 0, 1))
        self.assertEqual(tuple(proposal), ('unresolved', now))
        self.assertEqual(self.c.execute(
            "SELECT count(*) FROM knowledge_resolution_log WHERE investigation_id=? AND result='unresolved'",
            (old_id,),
        ).fetchone()[0], 1)
        self.assertEqual([row['id'] for row in resolver.list_items(brain, pending_only=True)], [young_id])
        stats = brain.stats()
        self.assertEqual((stats['investigations_open'], stats['investigations_unresolved']), (1, 1))
        graph_node = next(n for n in brain.graph_data()['nodes'] if n['id'] == f'e:investigation:{old_id}')
        self.assertEqual(graph_node['investigation_status'], 'unresolved')

    def test_in_flight_result_cannot_store_a_fact_after_expiry(self):
        deadline = brain.now()
        fact = 'DEMO FLEET ใช้ระบบจัดรถรับส่งพนักงานสำหรับรอบเช้า'
        user_source = {'id': 11, 'role': 'user', 'text': fact}
        proof = {'supported': True, 'claim': fact,
                 'evidence': [{'source_id': 11, 'role': 'user', 'quote': fact}]}
        unsupported = {'supported': False, 'claim': '', 'reason': 'no answer', 'evidence': []}
        with patch.object(brain, 'now', return_value=deadline - 7 * 24 * 60 * 60):
            iid = self.run_item(fact, unsupported)['investigations'][0]
        row = dict(self.c.execute('SELECT * FROM knowledge_investigations WHERE id=?', (iid,)).fetchone())
        with patch.object(brain, 'now', return_value=deadline - 1) as now:
            def model(*args, **kwargs):
                now.return_value = deadline
                return json.dumps(proof)
            with patch.object(brain, 'ollama_chat', side_effect=model):
                result = resolver.resolve(brain, row, [user_source])
        self.assertEqual(result['status'], 'unresolved')
        self.assertEqual(self.c.execute('SELECT count(*) FROM memories').fetchone()[0], 0)

    def test_new_evidence_resolves_an_earlier_open_question_automatically(self):
        out=self.run_item('SPRUCE Forklift ใช้ GPS รุ่นไหน',{'supported':False,'claim':'','project':'','reason':'ยังไม่มีข้อมูลรุ่น','evidence':[]},kind='question')
        iid=out['investigations'][0]
        self.assertEqual(self.c.execute('SELECT status FROM knowledge_investigations WHERE id=?',(iid,)).fetchone()[0],'needs_evidence')
        text='SPRUCE Forklift ใช้ GPS รุ่น TrackerX'
        mid=brain.remember(text,project='demo-forklift',source='codex')['id']
        checked=self.c.execute('SELECT checked_at FROM knowledge_investigations WHERE id=?',(iid,)).fetchone()[0]
        self.c.execute('UPDATE memories SET updated_at=? WHERE id=?',(checked+1,mid));self.c.commit()
        proof={'supported':True,'claim':text,'project':'demo-forklift','reason':'พบข้อมูลใหม่','evidence':[{'source_id':-mid,'role':'memory','quote':text}]}
        with patch.object(brain,'pending_digests',return_value=[]),patch.object(brain,'ollama_chat',return_value=json.dumps(proof,ensure_ascii=False)):
            self.assertTrue(brain.think_digest_one())
        self.assertEqual(self.c.execute('SELECT status FROM knowledge_investigations WHERE id=?',(iid,)).fetchone()[0],'resolved')


    def test_simulated_positions_cannot_be_presented_as_live_vehicle_data(self):
        text='SPRUCE Forklift รุ่นสาธิตใช้ข้อมูลจำลองและอัปเดตตำแหน่งทุก 3 วินาที'
        source={'id':-1,'role':'memory','text':text,'project':'demo-forklift'}
        out={'supported':True,'claim':'SPRUCE Forklift แสดงตำแหน่งรถยกจริงทุก 3 วินาที','project':'demo-forklift','reason':'overstated','evidence':[{'source_id':-1,'role':'memory','quote':text}]}
        checked,reason=resolver.validate(out,[source])
        self.assertIsNone(checked);self.assertIn('จำลอง',reason)

    def test_confirming_a_missing_detail_does_not_close_the_question(self):
        text='SPRUCE Forklift รถจริงยังไม่ได้เชื่อมต่อ ยังต้องหารุ่นอุปกรณ์ GPS'
        mid=brain.remember(text,project='demo-forklift',source='codex')['id']
        proof={'supported':True,'claim':text,'project':'demo-forklift','reason':'known gap','evidence':[{'source_id':-mid,'role':'memory','quote':text}]}
        out=self.run_item('SPRUCE Forklift ใช้ GPS รุ่นไหน',proof,kind='question')
        result=out['resolution_results'][0]
        self.assertEqual(result['status'],'needs_evidence')
        self.assertIsNotNone(result['memory_id'])


    def test_failed_ai_citation_retries_against_independent_sources(self):
        text='SPRUCE Signal Check อยู่บนเซิร์ฟเวอร์ SPRUCE'
        mid=brain.remember(text,project='spruce-check',source='codex')['id']
        src={'id':10,'role':'assistant','text':text}
        first={'supported':True,'claim':text,'project':'spruce-check','reason':'AI only',
               'evidence':[{'source_id':10,'role':'assistant','quote':text}]}
        second=dict(first,evidence=[{'source_id':-mid,'role':'memory','quote':text}])
        out={'summary':'draft','items':[{'type':'fact','content':text+' (confirmed context)','project':'spruce-check',
             'evidence':[{'source_id':10,'role':'assistant','quote':text}]}]}
        with patch.object(brain,'ollama_chat',side_effect=[json.dumps(first),json.dumps(second)]) as model:
            result=guard.persist(brain,agent='codex',sid='retry-fixture',through_turn=0,title='test',output=out,sources=[src])
        self.assertEqual(result['resolution_results'][0]['status'],'resolved')
        retry=json.loads(model.call_args_list[1].args[0][1]['content'])
        self.assertTrue(all(s['role']!='assistant' for s in retry['sources']))

if __name__=='__main__':unittest.main(verbosity=2)
