"""Google Calendar OAuth: real user approval required for writes."""
from pathlib import Path
from datetime import datetime,timedelta
ROOT=Path(__file__).resolve().parent
SCOPES=['https://www.googleapis.com/auth/calendar.events']
def service():
    from google.oauth2.credentials import Credentials
    from google.auth.transport.requests import Request
    from google_auth_oauthlib.flow import InstalledAppFlow
    from googleapiclient.discovery import build
    path=ROOT/'token.json';creds=Credentials.from_authorized_user_file(str(path),SCOPES) if path.exists() else None
    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:creds.refresh(Request())
        else:creds=InstalledAppFlow.from_client_secrets_file(str(ROOT/'credentials.json'),SCOPES).run_local_server(port=0)
        path.write_text(creds.to_json())
    return build('calendar','v3',credentials=creds)
def today():
    from zoneinfo import ZoneInfo
    start=datetime.now(ZoneInfo('Asia/Colombo')).replace(hour=0,minute=0,second=0,microsecond=0)
    return service().events().list(calendarId='primary',timeMin=start.isoformat(),timeMax=(start+timedelta(days=1)).isoformat(),singleEvents=True,orderBy='startTime').execute().get('items',[])
def create_event(title,start,end):
    s,e=datetime.fromisoformat(start),datetime.fromisoformat(end)
    if s.tzinfo is None or e.tzinfo is None or e<=s:raise ValueError('Provide offset-aware ISO times with end after start')
    if input(f'Create {title} from {start} to {end}? [y/N] ').lower()!='y':return 'Declined'
    return service().events().insert(calendarId='primary',body={'summary':title,'start':{'dateTime':start},'end':{'dateTime':end}}).execute()
if __name__=='__main__':print(today())
