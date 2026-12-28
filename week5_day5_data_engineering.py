import re
import pandas as pd
from bs4 import BeautifulSoup

def parse_reviews_html(html):return [p.get_text(strip=True) for p in BeautifulSoup(html,'html.parser').find_all('p',class_='review-text')]
def parse_html_table(html):
    table=BeautifulSoup(html,'html.parser').find('table')
    if table is None:return []
    headers=[th.get_text(strip=True) for th in table.find_all('th')]
    return [dict(zip(headers,[td.get_text(strip=True) for td in tr.find_all('td')])) for tr in table.find_all('tr') if tr.find_all('td')]
def parse_api_response(records,fields=('id','name','email')):return [{k:rec[k] for k in fields if k in rec} for rec in records]
def merge_paginated(pages):return [rec for page in pages for rec in page]
def parse_log_line(line):
    m=re.fullmatch(r'(\S+) - - \[([^]]+)\] "([A-Z]+) (\S+) HTTP/\d(?:\.\d)?" (\d{3}) (\d+)',line)
    if not m:return None
    ip,timestamp,method,path,status,size=m.groups();return dict(ip=ip,timestamp=timestamp,method=method,path=path,status=int(status),size=int(size))
def parse_logs(lines):return [record for line in lines if (record:=parse_log_line(line)) is not None]
EMAIL=r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b'
IP=r'\b(?:\d{1,3}\.){3}\d{1,3}\b'
def normalize_text(text):
    text=re.sub(EMAIL,'<email>',str(text),flags=re.I);text=re.sub(IP,'<ip>',text);return re.sub(r'\s+',' ',text.lower()).strip()
def custom_tokenize(text):return re.findall(EMAIL+'|'+IP+r'|\b[a-z]+\b',str(text).lower())
def save_to_csv(records,path):pd.DataFrame(records).to_csv(path,index=False)
