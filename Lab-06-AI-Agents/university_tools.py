"""Explicit offline sandbox and optional live Google tools. Sandbox never contacts Google."""
import sqlite3,json,re,datetime,base64
from pathlib import Path
from contextlib import closing
from email.message import EmailMessage
ROOT=Path(__file__).resolve().parent
SCOPES=['https://www.googleapis.com/auth/calendar.events','https://www.googleapis.com/auth/calendar.readonly','https://www.googleapis.com/auth/spreadsheets','https://www.googleapis.com/auth/documents','https://www.googleapis.com/auth/gmail.send']
def dates(start,end):
    s,e=datetime.datetime.fromisoformat(start),datetime.datetime.fromisoformat(end)
    if s.tzinfo is None or e.tzinfo is None or e<=s:raise ValueError('Use offset-aware ISO start/end, end after start')
    return s.astimezone(datetime.timezone.utc).isoformat(),e.astimezone(datetime.timezone.utc).isoformat()
class Sandbox:
    def __init__(self,path=ROOT/'sandbox.sqlite'):
        self.path=path
        with closing(sqlite3.connect(path)) as db,db:
            db.executescript('CREATE TABLE IF NOT EXISTS events(id INTEGER PRIMARY KEY,title TEXT,start TEXT,end TEXT);CREATE TABLE IF NOT EXISTS records(id TEXT PRIMARY KEY,status TEXT);CREATE TABLE IF NOT EXISTS docs(id INTEGER PRIMARY KEY,title TEXT,body TEXT);CREATE TABLE IF NOT EXISTS outbox(id INTEGER PRIMARY KEY,recipient TEXT,subject TEXT,body TEXT);');db.execute("INSERT OR IGNORE INTO records VALUES('DEMO001','Active')")
    def free_busy(self,start,end):
        s,e=dates(start,end)
        with closing(sqlite3.connect(self.path)) as db:return {'backend':'local sandbox','busy':db.execute('SELECT title,start,end FROM events WHERE start < ? AND end > ?',(e,s)).fetchall()}
    def create_event(self,title,start,end):
        s,e=dates(start,end)
        with closing(sqlite3.connect(self.path)) as db,db:
            db.execute('BEGIN IMMEDIATE')
            if db.execute('SELECT 1 FROM events WHERE start < ? AND end > ?',(e,s)).fetchone():raise ValueError('Time conflicts with existing event')
            return {'backend':'local sandbox','event_id':db.execute('INSERT INTO events(title,start,end) VALUES(?,?,?)',(title,s,e)).lastrowid}
    def today(self):
        from zoneinfo import ZoneInfo
        s=datetime.datetime.now(ZoneInfo('Asia/Colombo')).replace(hour=0,minute=0,second=0,microsecond=0);return self.free_busy(s.isoformat(),(s+datetime.timedelta(days=1)).isoformat())
    def read_record(self,student_id):
        with closing(sqlite3.connect(self.path)) as db:return {'backend':'local sandbox','record':db.execute('SELECT * FROM records WHERE id=?',(student_id,)).fetchone()}
    def update_record(self,student_id,status):
        with closing(sqlite3.connect(self.path)) as db,db:
            if not db.execute('UPDATE records SET status=? WHERE id=?',(status,student_id)).rowcount:raise ValueError('Unknown student')
        return self.read_record(student_id)
    def create_document(self,title,body):
        with closing(sqlite3.connect(self.path)) as db,db:return {'backend':'local sandbox','document_id':db.execute('INSERT INTO docs(title,body) VALUES(?,?)',(title,body)).lastrowid}
    def send_notification(self,recipient,subject,body):
        if not recipient.endswith('@example.invalid'):raise ValueError('Sandbox accepts only @example.invalid addresses')
        with closing(sqlite3.connect(self.path)) as db,db:return {'backend':'local sandbox','queued_not_sent':db.execute('INSERT INTO outbox(recipient,subject,body) VALUES(?,?,?)',(recipient,subject,body)).lastrowid}
class Google:
    """Live adapter; requires explicit configuration and approval at the agent boundary."""
    def __init__(self,sheet_id):
        from google.oauth2.credentials import Credentials
        from google.auth.transport.requests import Request
        from google_auth_oauthlib.flow import InstalledAppFlow
        from googleapiclient.discovery import build
        token=ROOT/'university_token.json';c=Credentials.from_authorized_user_file(str(token),SCOPES) if token.exists() else None
        if not c or not c.valid:
            if c and c.expired and c.refresh_token:c.refresh(Request())
            else:c=InstalledAppFlow.from_client_secrets_file(str(ROOT/'credentials.json'),SCOPES).run_local_server(port=0)
            token.write_text(c.to_json())
        self.cal=build('calendar','v3',credentials=c);self.sheets=build('sheets','v4',credentials=c);self.docs=build('docs','v1',credentials=c);self.gmail=build('gmail','v1',credentials=c);self.sheet_id=sheet_id
    def free_busy(self,start,end):
        dates(start,end);return self.cal.freebusy().query(body={'timeMin':start,'timeMax':end,'items':[{'id':'primary'}]}).execute()
    def today(self):
        from zoneinfo import ZoneInfo
        s=datetime.datetime.now(ZoneInfo('Asia/Colombo')).replace(hour=0,minute=0,second=0,microsecond=0);return self.cal.events().list(calendarId='primary',timeMin=s.isoformat(),timeMax=(s+datetime.timedelta(days=1)).isoformat(),singleEvents=True,orderBy='startTime').execute().get('items',[])
    def create_event(self,title,start,end):
        if self.free_busy(start,end)['calendars']['primary'].get('busy'):raise ValueError('Time conflicts')
        return self.cal.events().insert(calendarId='primary',body={'summary':title,'start':{'dateTime':start},'end':{'dateTime':end}}).execute()
    def _rows(self):return self.sheets.spreadsheets().values().get(spreadsheetId=self.sheet_id,range='Students!A2:B').execute().get('values',[])
    def read_record(self,student_id):return next((r for r in self._rows() if r and r[0]==student_id),None)
    def update_record(self,student_id,status):
        n=next((i for i,r in enumerate(self._rows(),2) if r and r[0]==student_id),None)
        if n is None:raise ValueError('Unknown student')
        return self.sheets.spreadsheets().values().update(spreadsheetId=self.sheet_id,range=f'Students!B{n}',valueInputOption='RAW',body={'values':[[status]]}).execute()
    def create_document(self,title,body):
        d=self.docs.documents().create(body={'title':title}).execute();self.docs.documents().batchUpdate(documentId=d['documentId'],body={'requests':[{'insertText':{'location':{'index':1},'text':body}}]}).execute();return d
    def send_notification(self,recipient,subject,body):
        m=EmailMessage();m['To']=recipient;m['Subject']=subject;m.set_content(body);return self.gmail.users().messages().send(userId='me',body={'raw':base64.urlsafe_b64encode(m.as_bytes()).decode()}).execute()
