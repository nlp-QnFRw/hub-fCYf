import hashlib
import json
import re
from pathlib import Path
from dotenv import dotenv_values
import pymysql
from .config import ROOT
from .store import uid, is_uuid

ARTIFACT_ROOT = ROOT / '.runtime/bizcode'

def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, default=str).encode()).hexdigest()

def parse_enum(source):
    entries = []
    for m in re.finditer(r'/\*\*((?:(?!\*/)[\s\S])*?)\*/\s*case\s+(\w+)\s*=\s*(-?\d+)\s*;', source):
        label = re.search(r'@label\s+([^\r\n*]+)', m[1])
        if not label:
            raise ValueError(f'{m[2]} 缺少 @label')
        entries.append(dict(key=m[2], value=str(int(m[3])), zh=label[1].strip()))
    if not entries or len(entries) != len(re.findall(r'\bcase\s+\w+\s*=', source)):
        raise ValueError('枚举格式不支持或缺少 case 注释')
    if len({e['key'] for e in entries}) != len(entries) or len({e['value'] for e in entries}) != len(entries):
        raise ValueError('枚举名称或数值重复')
    return entries

def connect_business(root):
    env = dotenv_values(Path(root) / '.env')
    try:
        return pymysql.connect(host=env.get('DB_HOST') or 'localhost', port=int(env.get('DB_PORT') or 3306), user=env.get('DB_USERNAME'), password=env.get('DB_PASSWORD') or '', database=env.get('DB_DATABASE'), charset='utf8mb4', cursorclass=pymysql.cursors.DictCursor, connect_timeout=5, read_timeout=10, write_timeout=10)
    except Exception:
        raise ValueError('业务 MySQL 连接失败，请检查业务项目 .env 和数据库服务') from None

def inspect_database(connection, entries):
    with connection.cursor() as c:
        c.execute('SET TRANSACTION READ ONLY')
        c.execute('START TRANSACTION WITH CONSISTENT SNAPSHOT')
        try:
            c.execute('SELECT id,`key`,is_sys FROM dics WHERE `key`=%s ORDER BY id', ('BIZ_CODE',))
            dics = list(c.fetchall())
            if len(dics) != 1 or int(dics[0]['is_sys']) != 1:
                raise ValueError('BIZ_CODE 系统字典必须唯一且已存在，请先修复 dics 映射')
            placeholders = ','.join(['%s'] * len(entries))
            c.execute(f'SELECT id,dic_id,dic_key,`key`,lang_type,value,label,description,is_int,is_sys FROM dic_items WHERE (dic_id=%s OR dic_key=%s) AND `key` IN ({placeholders}) ORDER BY `key`,lang_type,id', [dics[0]['id'], 'BIZ_CODE', *[e['key'] for e in entries]])
            rows = list(c.fetchall())
            results = []
            for e in entries:
                languages = []
                for lang, name in ((1, '中文'), (2, '英文'), (3, '阿拉伯文')):
                    found = [r for r in rows if r['key'] == e['key'] and int(r['lang_type']) == lang]
                    if len(found) > 1:
                        raise ValueError(f"{e['key']} 语言 {lang} 存在重复映射")
                    if any(str(r['dic_id']) != str(dics[0]['id']) or r['dic_key'] != 'BIZ_CODE' or str(r['value']) != e['value'] or int(r['is_int'] or 0) != 1 or int(r['is_sys'] or 0) != 1 for r in found):
                        raise ValueError(f"{e['key']} 数据库值或映射与枚举不一致")
                    existing = (found[0]['label'] or '') if found else ''
                    languages.append(dict(lang=lang, name=name, existing=existing, missing=not existing.strip()))
                results.append({**e, 'languages': languages})
            connection.commit()
            return dict(dictionary=dics[0], entries=results, fingerprint=digest(dict(dics=dics, rows=rows, entries=entries)))
        except Exception:
            connection.rollback()
            raise

def hex_text(value):
    return f"CONVERT(0x{str(value).encode('utf-8').hex()} USING utf8mb4)"

def generate_sql(inspection, translations):
    if not isinstance(translations, list) or len(translations) > 60:
        raise ValueError('translations 必须是最多60项的数组')
    entries = {e['key']: e for e in inspection['entries']}
    expected = {(e['key'], l['lang']) for e in entries.values() for l in e['languages'] if l['missing']}
    seen = set()
    for t in translations:
        if not isinstance(t, dict) or set(t) != {'key', 'lang', 'text'} or not isinstance(t['key'], str) or type(t['lang']) is not int or (t['key'], t['lang']) not in expected or not isinstance(t['text'], str) or not 0 < len(t['text'].strip()) or len(t['text']) > 255 or re.search(r'[\x00-\x08\x0b-\x1f]', t['text']):
            raise ValueError('翻译必须对应本次缺失语言，非空且不超过255字符')
        pair = (t['key'], t['lang'])
        if pair in seen:
            raise ValueError('翻译项重复')
        seen.add(pair)
        if t['lang'] == 1 and t['text'] != entries[t['key']]['zh']:
            raise ValueError('中文必须逐字使用枚举 @label')
    if seen != expected:
        raise ValueError('必须补全全部缺失语言')
    lines = ['-- BizCode 三语言补全；SQL 尚未执行，请在目标中央库审核执行。', '-- 保留已有非空 label，要求唯一 BIZ_CODE 系统字典。', 'SET NAMES utf8mb4;', 'START TRANSACTION;', "SELECT id FROM dics WHERE `key`='BIZ_CODE' FOR UPDATE;", "SET @biz_dic_id=(SELECT id FROM dics WHERE `key`='BIZ_CODE' AND is_sys=1);", "SET @biz_dic_count=(SELECT COUNT(*) FROM dics WHERE `key`='BIZ_CODE');"]
    for t in translations:
        key, text, value = hex_text(t['key']), hex_text(t['text']), hex_text(entries[t['key']]['value'])
        where = f"dic_id=@biz_dic_id AND dic_key='BIZ_CODE' AND `key`={key} AND lang_type={t['lang']}"
        lines += [f"INSERT INTO dic_items (dic_id,dic_key,`key`,lang_type,value,label,description,is_int,is_sys,sort,created_at,updated_at) SELECT @biz_dic_id,'BIZ_CODE',{key},{t['lang']},{value},{text},{text},1,1,50,NOW(),NOW() WHERE @biz_dic_count=1 AND @biz_dic_id IS NOT NULL AND NOT EXISTS(SELECT 1 FROM dic_items WHERE {where});", f"UPDATE dic_items SET label={text},description={text},updated_at=NOW() WHERE {where} AND @biz_dic_count=1 AND value={value} AND is_int=1 AND is_sys=1 AND (label IS NULL OR TRIM(label)='');"]
    return '\n'.join([*lines, 'COMMIT;', ''])

def matches(messages):
    return bool(re.search(r'biz[_\s-]?code|业务码|错误码.*翻译', '\n'.join(m['content'] for m in messages[-3:]), re.I))

class Bizcode:
    def __init__(self, root, owner):
        self.root, self.owner = Path(root), owner
        self.instructions = (ROOT / 'skills/bizcode-sql-sync/SKILL.md').read_text(encoding='utf-8')
        self.snapshots = {}

    def load(self):
        langs = parse_enum((self.root / 'app/Consts/DicItemLangType.php').read_text(encoding='utf-8'))
        if {(e['key'], e['value']) for e in langs} != {('ZH', '1'), ('EN', '2'), ('AR', '3')}:
            raise ValueError('语言枚举变化，目前仅支持 ZH=1、EN=2、AR=3')
        return parse_enum((self.root / 'app/Consts/BizCode.php').read_text(encoding='utf-8'))

    def inspect(self, entries):
        c = connect_business(self.root)
        try:
            return inspect_database(c, entries)
        finally:
            c.close()

    def execute(self, name, args):
        if not isinstance(args, dict):
            raise ValueError('参数必须为对象')
        if name == 'bizcode_inspect':
            keys = args.get('keys')
            if set(args) != {'keys'} or not isinstance(keys, list) or len(keys) > 20 or not all(isinstance(k, str) for k in keys) or len(set(keys)) != len(keys):
                raise ValueError('keys 必须是不重复的名称数组，最多20项')
            all_entries = self.load()
            if not keys:
                return dict(catalog=all_entries, note='目录并非数据库检查结果，请指定 keys 检查')
            if not set(keys) <= {e['key'] for e in all_entries}:
                raise ValueError('枚举名称不存在，请先在业务项目声明 case 和 @label')
            result = self.inspect([e for e in all_entries if e['key'] in keys])
            inspection_id = uid()
            self.snapshots[inspection_id] = {**result, 'source': digest(all_entries)}
            return {k: v for k, v in dict(inspectionId=inspection_id, **result, sqlExecuted=False).items() if k != 'fingerprint'}
        if name != 'bizcode_generate_sql' or set(args) != {'inspectionId', 'translations'} or not isinstance(args['inspectionId'], str):
            raise ValueError('未知工具或参数')
        snapshot = self.snapshots.get(args['inspectionId'])
        if not snapshot:
            raise ValueError('检查标识无效，请在本轮先检查数据库')
        all_entries = self.load()
        if digest(all_entries) != snapshot['source']:
            raise ValueError('枚举已变化，请重新检查')
        current = self.inspect([e for e in all_entries if e['key'] in {s['key'] for s in snapshot['entries']}])
        if current['fingerprint'] != snapshot['fingerprint']:
            raise ValueError('数据库已变化，请重新检查')
        sql = generate_sql(snapshot, args['translations'])
        if not is_uuid(self.owner):
            raise ValueError('文件归属无效')
        artifact_id = uid()
        path = ARTIFACT_ROOT / self.owner / f'{artifact_id}.sql'
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('x', encoding='utf-8') as f:
            f.write(sql)
        del self.snapshots[args['inspectionId']]
        return dict(sqlExecuted=False, downloadUrl=f'/api/bizcode/artifacts/{artifact_id}', file=str(path), translations=args['translations'], note='仅生成文件，尚未执行SQL。审核后在目标中央数据库执行，必要时清理Laravel字典缓存。')
