/** Genuine SynthRAD files only: explicit frozen IDs, member CRC, lossless bytes.
 * Adapted from the archived FedSynthCT range reader. No index-based case selection.
 */
import { RemoteZipPointer } from '@gyng/remote-zip';
import fs from 'node:fs/promises';
import path from 'node:path';
import { createHash } from 'node:crypto';
import { makeRetryFetch } from '../retry_fetch_wrapper.mjs';

const ARCHIVE = 'https://zenodo.org/records/7260705/files/Task1.zip?download=1';
const ARCHIVE_BYTES = 14_471_900_926;
const sha256 = bytes => createHash('sha256').update(bytes).digest('hex');
const flags = {};
for (let i=2; i<process.argv.length; i+=2) {
  const key=process.argv[i], value=process.argv[i+1];
  if (!['--out','--manifest','--manifest-sha256','--case-ids'].includes(key) || !value || key in flags)
    throw new Error('Required unique arguments: --out DIR --manifest CSV --manifest-sha256 SHA --case-ids ID,ID');
  flags[key]=value;
}
if (Object.keys(flags).length !== 4) throw new Error('All four explicit arguments are required');
const ids=flags['--case-ids'].split(',');
if (!ids.length || ids.some(id=>!/^1B[ABC]\d{3}$/.test(id)) || new Set(ids).size!==ids.length)
  throw new Error('Invalid or duplicate explicit case IDs');
const manifestBytes=await fs.readFile(flags['--manifest']);
if (sha256(manifestBytes)!==flags['--manifest-sha256']) throw new Error('Frozen cohort manifest hash mismatch');
const lines=manifestBytes.toString('utf8').trim().split(/\r?\n/);
if (lines.shift()!=='case_id,center,cohort_role') throw new Error('Unexpected frozen cohort schema');
const cohort=new Map();
for (const line of lines) {
  const parts=line.split(',');
  if (parts.length!==3 || !/^1B[ABC]\d{3}$/.test(parts[0]) || parts[0][2]!==parts[1] ||
      parts[2]!=='primary_162_frozen' || cohort.has(parts[0])) throw new Error('Invalid frozen cohort row');
  cohort.set(parts[0],parts[1]);
}
if (cohort.size!==162 || ['A','B','C'].some(c=>[...cohort.values()].filter(x=>x===c).length!==54))
  throw new Error('Frozen cohort is not the fixed balanced 162');
if (ids.some(id=>!cohort.has(id))) throw new Error('Requested case is outside frozen primary cohort');
const outRoot=path.resolve(flags['--out']);
await fs.mkdir(outRoot,{recursive:true});
if ((await fs.readdir(outRoot)).length) throw new Error('Output directory must be empty; prior originals are never overwritten');
const receipt={
  status:'incomplete', archive:ARCHIVE, archive_bytes:ARCHIVE_BYTES,
  full_archive_checksum_recomputed:false, expected_case_ids:ids,
  cohort_manifest_sha256:sha256(manifestBytes), selected:[], manifest:[],
  retry_policy:'Maximum four retries per transient public Zenodo GET only; no auth, permanent or CRC retries',
  source_extractor_sha256:sha256(await fs.readFile(new URL(import.meta.url))),
  source_retry_wrapper_sha256:sha256(await fs.readFile(new URL('../retry_fetch_wrapper.mjs',import.meta.url))),
  source_commit:process.env.GITHUB_SHA ?? null, run_id:process.env.GITHUB_RUN_ID ?? null,
  started_utc:new Date().toISOString(), error:null,
};
async function saveReceipt() {
  const name=path.join(outRoot,'extraction_manifest.json');
  await fs.writeFile(name+'.tmp',JSON.stringify(receipt,null,2)+'\n');
  await fs.rename(name+'.tmp',name);
}
await saveReceipt();
// HEAD supplies only the already published archive length. Every payload request
// remains an ordinary public byte-range GET to the original archive host.
const boundedFetch=makeRetryFetch(globalThis.fetch);
globalThis.fetch=async (input,init={})=>{
  const method=String(init.method || (typeof input==='object' && input.method) || 'GET').toUpperCase();
  const raw=typeof input==='string' || input instanceof URL ? String(input) : input.url;
  const url=new URL(raw);
  if (method==='HEAD' && url.hostname==='zenodo.org' && url.pathname==='/records/7260705/files/Task1.zip')
    return new Response(null,{status:200,headers:{'content-length':String(ARCHIVE_BYTES)}});
  return boundedFetch(input,init);
};
try {
  const zip=await new RemoteZipPointer({url:new URL(ARCHIVE),timeoutMs:180000,
    requestInit:{cache:'no-store',headers:{'User-Agent':'FedSynthCT-Research-Reanalysis/1.0',Accept:'application/octet-stream,*/*'}}}).populate();
  const entries=zip.files().map(entry=>entry.filename);
  const entrySet=new Set(entries), mapping=new Map();
  for (const filename of entries) {
    const match=filename.match(/(?:^|\/)Task1\/brain\/(1B[ABC]\d{3})\/mr\.nii\.gz$/);
    if (!match) continue;
    if (mapping.has(match[1])) throw new Error('Ambiguous duplicate archive case '+match[1]);
    mapping.set(match[1],filename.slice(0,-'/mr.nii.gz'.length));
  }
  for (const caseId of ids) {
    const directory=mapping.get(caseId);
    if (!directory) throw new Error('Explicit requested case missing from archive: '+caseId);
    for (const filename of ['mr.nii.gz','ct.nii.gz','mask.nii.gz'])
      if (!entrySet.has(`${directory}/${filename}`)) throw new Error(`Missing archive member: ${directory}/${filename}`);
    receipt.selected.push({case_id:caseId,center:cohort.get(caseId),directory});
  }
  await saveReceipt();
  for (const item of receipt.selected) {
    const caseDir=path.join(outRoot,item.case_id);
    await fs.mkdir(caseDir,{recursive:true});
    for (const filename of ['mr.nii.gz','ct.nii.gz','mask.nii.gz']) {
      const member=`${item.directory}/${filename}`;
      console.log('Fetching genuine archive member:',member);
      const bytes=await zip.fetch(member,undefined,{maxUncompressedSize:1024*1024*1024,verifyCrc:true,timeoutMs:300000});
      if (!bytes || bytes.byteLength<2 || bytes[0]!==0x1f || bytes[1]!==0x8b)
        throw new Error('Empty or non-gzip member; no retry: '+member);
      const target=path.join(caseDir,filename);
      await fs.writeFile(target+'.partial',bytes);
      await fs.rename(target+'.partial',target);
      receipt.manifest.push({center:item.center,case_id:item.case_id,member,
        path:`${item.case_id}/${filename}`,bytes:bytes.byteLength,sha256:sha256(bytes),crc_verified_before_write:true});
      await saveReceipt();
    }
  }
  receipt.status='complete';receipt.finished_utc=new Date().toISOString();await saveReceipt();
  console.log('Completed exact originals:',ids.join(', '));
} catch (error) {
  receipt.error=String(error?.message ?? error);receipt.failed_utc=new Date().toISOString();
  await saveReceipt();throw error;
}
