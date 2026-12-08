"""Read small, provider-bound result ZIPs without extracting or changing them."""
from __future__ import annotations
import csv
import hashlib
import io
import json
from pathlib import Path,PurePosixPath
import re
import stat
import zipfile


def sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()


def bytes_sha(data):return hashlib.sha256(data).hexdigest()


def json_data(text):
    def pairs(items):
        result={}
        for key,value in items:
            if key in result:raise ValueError('Duplicate JSON key: '+key)
            result[key]=value
        return result
    def bad_constant(value):raise ValueError('Nonfinite JSON constant: '+value)
    return json.loads(text,object_pairs_hook=pairs,parse_constant=bad_constant)


def csv_data(text):
    reader=csv.DictReader(io.StringIO(text))
    if not reader.fieldnames or len(set(reader.fieldnames))!=len(reader.fieldnames):raise ValueError('Missing/duplicate CSV columns')
    rows=list(reader)
    if any(None in row or any(v is None for v in row.values()) for row in rows):raise ValueError('Malformed CSV row')
    return rows


def select_inventory(path,protocol):
    raw=json_data(Path(path).read_text());entries=raw.get('artifacts') if isinstance(raw,dict) else raw
    if not isinstance(entries,list):raise ValueError('Provider inventory must contain an artifacts list')
    selected={}
    for role,name in protocol['artifacts'].items():
        found=[a for a in entries if a.get('name')==name]
        if len(found)!=1:raise ValueError('Missing or ambiguous authenticated artifact: '+name)
        item=found[0];run=item.get('workflow_run',{});artifact_id=item.get('id')
        if isinstance(artifact_id,bool) or not isinstance(artifact_id,int) or artifact_id<=0:raise ValueError('Invalid provider artifact ID')
        if str(run.get('id'))!=str(protocol['run_id']) or run.get('head_sha')!=protocol['source_commit']:
            raise ValueError('Provider run/commit differs from the predeclared execution')
        expected=f"https://api.github.com/repos/{protocol['repository']}/actions/artifacts/{artifact_id}"
        if item.get('url')!=expected or item.get('expired') is not False:raise ValueError('Wrong repository or expired provider artifact')
        if not re.fullmatch(r'sha256:[a-f0-9]{64}',str(item.get('digest',''))):raise ValueError('Missing authenticated SHA256 digest')
        size=item.get('size_in_bytes')
        if isinstance(size,bool) or not isinstance(size,int) or not 0<size<=128*1024*1024:
            raise ValueError('Expected a small complete aggregate ZIP, not patient volumes')
        selected[role]=item
    if len({v['id'] for v in selected.values()})!=3:raise ValueError('Different input roles reuse one provider artifact')
    return selected


class VerifiedArchive:
    def __init__(self,path,provider,checksum_member):
        self.path=Path(path).resolve();self.provider=provider
        if self.path.stat().st_size!=provider['size_in_bytes'] or sha256(self.path)!=provider['digest'].split(':',1)[1]:
            raise ValueError('Local ZIP differs from authenticated provider size or SHA256: '+str(path))
        self.zip=zipfile.ZipFile(self.path);infos=self.zip.infolist();names=[i.filename for i in infos]
        if len(set(names))!=len(names):self.close();raise ValueError('Duplicate ZIP member names')
        self.names={i.filename for i in infos if not i.is_dir()}
        if sum(i.file_size for i in infos)>512*1024*1024:self.close();raise ValueError('Oversized aggregate payload')
        for info in infos:
            p=PurePosixPath(info.filename)
            if p.is_absolute() or '..' in p.parts or '\\' in info.filename or stat.S_ISLNK(info.external_attr>>16):
                self.close();raise ValueError('Unsafe archive member')
        recorded={}
        for line in self.read_text(checksum_member).splitlines():
            digest,name=line.split('  ',1)
            if name in recorded or not re.fullmatch('[a-f0-9]{64}',digest):raise ValueError('Invalid internal checksum manifest')
            recorded[name]=digest
        if set(recorded)!=self.names-{checksum_member}:raise ValueError('Checksum manifest does not cover exactly every aggregate payload')
        for name,digest in recorded.items():
            if bytes_sha(self.read(name))!=digest:raise ValueError('Internal payload digest differs: '+name)
        self.checksum_member=checksum_member

    def close(self):self.zip.close()
    def read(self,name):
        if name not in self.names:raise ValueError('Missing exact archive member: '+name)
        return self.zip.read(name)  # Reading the full member also verifies its ZIP CRC.
    def read_text(self,name):return self.read(name).decode('utf-8-sig')
    def json(self,name):return json_data(self.read_text(name))
    def csv(self,name):return csv_data(self.read_text(name))
    def member_sha(self,name):return bytes_sha(self.read(name))
    def receipt(self):
        return {'artifact_id':self.provider['id'],'artifact_name':self.provider['name'],
          'workflow_run_id':self.provider['workflow_run']['id'],'head_sha':self.provider['workflow_run']['head_sha'],
          'zip_sha256':self.provider['digest'].split(':',1)[1],'zip_bytes':self.provider['size_in_bytes'],
          'internal_manifest_sha256':self.member_sha(self.checksum_member),'all_payload_hashes_and_member_crc_verified':True}
