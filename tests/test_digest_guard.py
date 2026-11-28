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


def source(text, role='assistant', sid=1):
    return {'id':sid,'role':role,'text':text}


def item(text, quote=None, role='assistant', sid=1, project='', kind='fact'):
    return {'content':text,'type':kind,'project':project,
            'evidence':[{'source_id':sid,'role':role,'quote':quote or text}]}


class GuardTests(ExampleProjects, unittest.TestCase):
    def setUp(self):
        super().setUp()
        self.tmp=tempfile.TemporaryDirectory()
        self.old_db,self.old_path,self.old_embed=brain._DB,brain.DB_PATH,brain._embed_one
        brain._DB=None;brain.DB_PATH=Path(self.tmp.name)/'test.db'
        # Intentionally identical embeddings exercise false-positive similarity boundaries.
        brain._embed_one=lambda *a,**kw:np.array([1.,0.,0.,0.],dtype=np.float32)
        self.con=brain.db()
        self.full_persist=guard.persist
        guard.persist=getattr(guard.persist,'_base_persist',guard.persist)

    def tearDown(self):
        guard.persist=self.full_persist
        brain._DB.close();brain._DB=self.old_db;brain.DB_PATH=self.old_path;brain._embed_one=self.old_embed
        self.tmp.cleanup()

    def persist(self, items, sources, document=False, summary='โมเดลเดาว่ารวมทั้งหมด 99999 เที่ยว', title=None):
        return guard.persist(brain,agent='file' if document else 'codex',sid='test',through_turn=0,
                             title=title or ('ACME.xlsx' if document else 'Shared Brain'),
                             output={'summary':summary,'items':items},sources=sources,document=document)

    def active(self):
        return self.con.execute("SELECT count(*) FROM memories WHERE status='active'").fetchone()[0]

    def test_project_is_per_item_and_does_not_inherit_chat_scope(self):
        a='Acme API รายงานตอบ 401 โดยสาเหตุยังไม่ยืนยัน'
        b='SPRUCE WEB ระบบข่าวอยู่ใน release demo-r7-news'
        result=self.persist([item(a,project='shared-brain'),item(b,sid=2,project='shared-brain')],
                            [source(a),source(b,sid=2)])
        self.assertEqual(result['queued'],0)
        self.assertEqual(result['skipped'],2)
        self.assertEqual(self.active(),0)
        projects={r['project'] for r in self.con.execute('SELECT project FROM auto_digest_proposals')}
        self.assertEqual(projects,{'acme-shuttle','spruce-website'})
        self.assertIsNone(self.con.execute('SELECT project FROM digests').fetchone()[0])

    def test_document_never_creates_user_preferences(self):
        text='ผู้ใช้ชอบรับรถเวลา 08:00 ทุกเช้า'
        out=guard.evaluate(item(text,role='document',kind='preference'),[source(text,'document')],document=True,title='ACME.xlsx')
        self.assertEqual(out['status'],'rejected')
        self.assertIn('document_cannot_define_user_preference_decision_todo_or_lesson',out['reasons'])

    def test_assistant_suggestion_is_not_a_user_decision(self):
        text='SPRUCE ควรเพิ่มระบบข่าวก่อนเพราะจะทำให้แก้เนื้อหาง่าย'
        result=guard.evaluate(item(text,kind='decision'),[source(text)])
        self.assertEqual(result['status'],'rejected')

    def test_fabricated_quote_or_wrong_role_cannot_ground_a_claim(self):
        s=source('Acme อยู่บนเซิร์ฟเวอร์ตัวจริง')
        for proposed in [item('Acme ส่งอีเมลเรียบร้อยแล้ว'),item(s['text'],role='user')]:
            self.assertEqual(guard.evaluate(proposed,[s])['status'],'rejected')

    def test_unsupported_aggregate_is_rejected(self):
        quote='Acme รายการ M-07 มีจำนวน 17 เที่ยว'
        out=guard.evaluate(item('Acme รวมทั้งเดือน 3579 เที่ยว',quote=quote),[source(quote)])
        self.assertIn('unsupported_numbers',out['reasons'])
        self.assertEqual(out['status'],'rejected')

    def test_source_itself_calling_an_ip_a_fingerprint_is_flagged(self):
        text='DEMO FLEET ใช้ fingerprint 192.0.2.42'
        self.assertEqual(guard.evaluate(item(text),[source(text)])['status'],'rejected')

    def test_sheet_and_asof_are_required_for_numeric_document_claims(self):
        quote='Acme มียอดรวม 2468 เที่ยว'
        out=guard.evaluate(item(quote,role='document'),[source(quote,'document')],document=True,title='ACME.xlsx')
        self.assertIn('numeric_document_claim_needs_sheet_and_asof',out['reasons'])
        self.assertEqual(out['status'],'eligible')

    def test_ambiguous_project_is_unassigned_not_fuzzy_matched(self):
        text='Acme และ SPRUCE WEB เป็นคนละระบบ'
        out=guard.evaluate(item(text,project='shared-brain'),[source(text)])
        self.assertIsNone(out['project'])
        self.assertIn('ambiguous_project',out['reasons'])

    def test_model_prose_is_not_the_published_digest(self):
        text='DEMO FLEET ยังไม่ยืนยันสาเหตุของอาการ'
        self.persist([item(text)],[source(text)])
        digest=self.con.execute('SELECT summary FROM digests').fetchone()[0]
        self.assertNotIn('99999',digest)
        self.assertIn(text,digest)
        self.assertIn('ยังไม่ยืนยัน',digest)

    def test_duplicate_does_not_refresh_or_reinforce_trusted_memory(self):
        text='DEMO FLEET ใช้ข้อมูลที่ตรวจยืนยันแล้วเป็นฐาน'
        saved=brain.remember(text,project='demo-fleet')
        old=dict(self.con.execute('SELECT * FROM memories WHERE id=?',(saved['id'],)).fetchone())
        self.persist([item(text)],[source(text)])
        new=dict(self.con.execute('SELECT * FROM memories WHERE id=?',(saved['id'],)).fetchone())
        self.assertEqual(old,new)
        self.assertEqual(self.con.execute('SELECT status FROM auto_digest_proposals').fetchone()[0],'duplicate')

    def test_retry_is_idempotent_and_checkpoint_never_goes_backwards(self):
        text='DEMO FLEET ตรวจข้อมูลก่อนจัดรถเสมอ'
        self.persist([item(text)],[source(text)])
        self.persist([item(text)],[source(text)])
        self.assertEqual(self.con.execute('SELECT count(*) FROM auto_digest_proposals').fetchone()[0],1)
        self.assertEqual(self.active(),0)


    def test_user_reply_does_not_attribute_ai_question_to_user(self):
        raw='<send_user_message_question_reply>\n'+json.dumps([{'question':'คุณชอบให้ deploy อัตโนมัติไหม','answer':'ยังไม่ต้อง deploy'}],ensure_ascii=False)+'\n</send_user_message_question_reply>'
        sources=guard.sources_from_rows([{'id':1,'user_text':raw,'answer_text':''}])
        self.assertEqual(sources[0]['text'],'ยังไม่ต้อง deploy')
        self.assertNotIn('ชอบ',sources[0]['text'])

    def test_legacy_arrays_without_provenance_fail_closed(self):
        out=guard.persist(brain,agent='codex',sid='old',through_turn=0,title='old',
                          output={'facts':['DEMO FLEET ติดตั้งเสร็จแล้ว'],'preferences':['ชอบให้ deploy อัตโนมัติ']},sources=[])
        self.assertEqual(out['rejected'],2);self.assertEqual(self.active(),0)

    def test_auto_lesson_reviewer_cannot_promote_itself(self):
        with patch.object(brain,'ollama_chat',side_effect=AssertionError('must not ask model to approve itself')):
            self.assertFalse(brain.think_review_candidate())

    def test_nearby_embedding_does_not_reinforce_a_different_rule(self):
        a=brain.learn('เมื่อพบข้อมูลหายให้ตรวจเซิร์ฟเวอร์ก่อน',project='demo-fleet')
        b=brain.learn('เมื่อพบข้อมูลผิดหมวดให้ตรวจเอกสารต้นทาง',project='demo-fleet')
        self.assertNotEqual(a['id'],b['id'])
        self.assertEqual(self.con.execute('SELECT reinforced FROM memories WHERE id=?',(a['id'],)).fetchone()[0],0)

    def test_chat_worker_uses_new_guard_and_ignores_summary_feedback(self):
        self.con.execute("INSERT INTO turns(agent,session_id,turn_index,title,user_text,answer_text,ts,hash) VALUES ('codex','test',0,'Shared Brain','ตรวจ Acme','Acme ยังไม่ deploy',?,'chat-fixture')",(brain.now(),));self.con.commit()
        tid=self.con.execute('SELECT id FROM turns').fetchone()[0]
        payload={'summary':'เดาว่า deploy แล้ว','items':[item('Acme ยังไม่ deploy',sid=tid,project='shared-brain')]}
        reflected={'agent':'codex','conversation_id':'test','title':'Shared Brain','project':'shared-brain',
                   'turns_in_this_batch':'0..0 of 0','through_turn':0,'previous_summary':'INJECTED OLD ERROR','already_known_memories':['INJECTED KNOWN ERROR']}
        def model(messages,*a,**kw):
            text=json.dumps(messages,ensure_ascii=False)
            self.assertNotIn('INJECTED',text)
            return json.dumps(payload,ensure_ascii=False)
        with patch.object(brain,'pending_digests',return_value=[{'agent':'codex','conversation_id':'test'}]),patch.object(brain,'reflect',return_value=reflected),patch.object(brain,'ollama_chat',side_effect=model):
            self.assertTrue(brain.think_digest_one())
        self.assertEqual(self.active(),0)
        self.assertEqual(self.con.execute('SELECT project FROM auto_digest_proposals').fetchone()[0],'acme-shuttle')

    def test_file_worker_cannot_write_active_even_with_injected_preferences(self):
        self.con.execute("INSERT INTO turns(agent,session_id,turn_index,title,user_text,answer_text,ts,hash) VALUES ('file','test',0,'ACME.xlsx','','Acme มียอดรวม 2468 เที่ยว',?,'file-fixture')",(brain.now(),));self.con.commit()
        tid=self.con.execute('SELECT id FROM turns').fetchone()[0]
        payload={'summary':'ชอบรถเช้า','items':[item('ผู้ใช้ชอบรถเช้า',quote='Acme มียอดรวม 2468 เที่ยว',sid=tid,role='document',kind='preference')]}
        with patch.object(brain,'ollama_chat',return_value=json.dumps(payload,ensure_ascii=False)):
            self.assertTrue(brain.think_digest_file({'conversation_id':'test','title':'ACME.xlsx'}))
        self.assertEqual(self.active(),0)
        self.assertEqual(self.con.execute('SELECT status FROM auto_digest_proposals').fetchone()[0],'rejected')

    def test_malformed_evidence_fails_closed_without_crashing_worker(self):
        bad=item('DEMO FLEET มีข้อมูลใหม่ที่ต้องตรวจ')
        bad['evidence'][0]['role']={'not':'a role'}
        out=self.persist([bad],[source('DEMO FLEET มีข้อมูลใหม่ที่ต้องตรวจ')])
        self.assertEqual(out['rejected'],1)
        self.assertEqual(self.active(),0)

    def test_legacy_summary_is_clearly_marked_unverified(self):
        result=guard.display_summary({'summary':'ข้อมูลสรุปเก่าที่ยังไม่ตรวจ','digested_by':'local:qwen3:4b'})
        self.assertTrue(result.startswith('[สรุปเดิมยังไม่ตรวจยืนยัน'))



    def test_literal_document_fact_is_saved_without_user_review(self):
        text='SPRUCE WEB ระบบข่าวมีหมวดข่าวบริษัทและบทความ'
        out=self.persist([item(text,role='document')],[source(text,'document')],document=True,title='SPRUCE WEB.pdf')
        self.assertEqual(out['queued'],0)
        self.assertEqual(self.active(),1)
        row=self.con.execute('SELECT content,scope FROM memories').fetchone()
        self.assertIn(text,row['content']);self.assertEqual(row['scope'],'project:spruce-website')

    def test_file_worker_saves_lightly_edited_content_with_verbatim_evidence(self):
        title = 'SPRUCE WEB 2026.pdf'
        quote = 'SPRUCE WEB ระบบข่าว\nมีหมวดข่าวบริษัทและบทความ'
        content = 'SPRUCE WEB ระบบข่าว มีหมวดข่าวบริษัทและบทความ.'
        self.con.execute(
            "INSERT INTO turns(agent,session_id,turn_index,title,user_text,answer_text,ts,hash) "
            "VALUES ('file','test',0,?,'',?,?,'polished-file-fixture')",
            (title, quote, brain.now()),
        )
        self.con.commit()
        tid = self.con.execute('SELECT id FROM turns').fetchone()[0]
        attributed_content = f'ตามเอกสาร {title}: {content}'
        payload = {'items': [item(attributed_content, quote=quote, sid=tid, role='document')]}
        with patch.object(brain, 'ollama_chat', return_value=json.dumps(payload, ensure_ascii=False)):
            self.assertTrue(brain.think_digest_file({'conversation_id': 'test', 'title': title}))

        row = self.con.execute('SELECT content, note, scope FROM memories').fetchone()
        self.assertEqual(row['content'], attributed_content)
        self.assertEqual(row['scope'], 'project:spruce-website')
        stored = json.loads(row['note'].split('Verbatim evidence: ', 1)[1])
        self.assertEqual(stored, payload['items'][0]['evidence'])

    def test_document_cleanup_cannot_change_claim_or_quote(self):
        quote = 'SPRUCE WEB ระบบข่าว\nไม่มีหมวดบทความ'
        changed_claim = 'SPRUCE WEB ระบบข่าว มีหมวดบทความ'
        reformatted_quote = quote.replace('\n', ' ')
        sources = [source(quote, 'document')]
        out = self.persist(
            [item(changed_claim, quote=quote, role='document'),
             item(reformatted_quote, quote=reformatted_quote, role='document')],
            sources, document=True, title='SPRUCE WEB.pdf',
        )
        self.assertEqual(out['skipped'], 1)
        self.assertEqual(out['rejected'], 1)
        self.assertEqual(self.active(), 0)
        rejected = self.con.execute(
            "SELECT reasons FROM auto_digest_proposals WHERE status='rejected'"
        ).fetchone()
        self.assertIn('quote_not_in_source', json.loads(rejected['reasons']))

    def test_chat_fact_still_requires_literal_content(self):
        quote = 'SPRUCE WEB ระบบข่าวมีหมวดข่าวบริษัท'
        out = self.persist([item(quote + '.', quote=quote, role='user')], [source(quote, 'user')])
        self.assertEqual(out['skipped'], 1)
        self.assertEqual(self.active(), 0)

    def test_numeric_document_fact_keeps_sheet_and_timestamp(self):
        text='Acme ชีตเดินรถเสร็จจริง รวม 2468 เที่ยว อัปเดต 10/02/2570 09:55'
        out=self.persist([item(text,role='document')],[source(text,'document')],document=True)
        self.assertEqual(self.active(),1)
        self.assertEqual(out['queued'],0)
        self.assertIn(text,self.con.execute('SELECT content FROM memories').fetchone()[0])

    def test_explicit_first_person_preference_is_saved_automatically(self):
        text='ผมไม่ชอบกรอกรหัส SSH ซ้ำ'
        out=self.persist([item(text,role='user',kind='preference')],[source(text,'user')])
        self.assertEqual(self.active(),1);self.assertEqual(out['queued'],0)
        self.assertEqual(self.con.execute('SELECT scope FROM memories').fetchone()[0],'global')


if __name__=='__main__':
    unittest.main(verbosity=2)
