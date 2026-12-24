import os
import json
from pathlib import Path
import pytest
from backend.bizcode import parse_enum,generate_sql,connect_business,inspect_database,Bizcode,ARTIFACT_ROOT
from backend.store import uid
from dotenv import dotenv_values

SOURCE='/** @label 枚举说明 */ enum BizCode:int { /** @label 余额不足 */ case BALANCE_FUNDS=1012; }'
ENTRY=dict(key='BALANCE_FUNDS',value='1012',zh='余额不足')
INSPECTION=dict(entries=[dict(**ENTRY,languages=[dict(lang=l,missing=l!=1,existing='余额不足' if l==1 else '') for l in (1,2,3)])])
TRANSLATIONS=[dict(key=ENTRY['key'],lang=2,text="Balance's \\ ; DROP TABLE dics; --"),dict(key=ENTRY['key'],lang=3,text='رصيد غير كاف')]

def test_enum_and_sql_validation():
    assert parse_enum(SOURCE)==[ENTRY]
    for source in (SOURCE.replace('}', '/** @label 重复 */ case OTHER=1012;}'),SOURCE.replace('/** @label 余额不足 */','')):
        with pytest.raises(ValueError):parse_enum(source)
    sql=generate_sql(INSPECTION,TRANSLATIONS)
    assert 'DROP TABLE' not in sql and 'NOT EXISTS' in sql and 'FOR UPDATE' in sql
    for translations in (TRANSLATIONS[:1],[TRANSLATIONS[0],TRANSLATIONS[0]],TRANSLATIONS+[dict(key=ENTRY['key'],lang=1,text='覆盖')]):
        with pytest.raises(ValueError):generate_sql(INSPECTION,translations)
    with pytest.raises(ValueError):generate_sql(dict(entries=[dict(**ENTRY,languages=[dict(lang=1,missing=True)])]),[dict(key=ENTRY['key'],lang=1,text='改变中文')])

@pytest.mark.database
@pytest.mark.skipif(os.getenv('RUN_BIZCODE_DB_TESTS')!='true',reason='set RUN_BIZCODE_DB_TESTS=true')
def test_mysql_isolated_idempotence_stale_snapshot_and_mapping(tmp_path):
    root=Path(os.getenv('BIZCODE_TEST_PROJECT_ROOT','E:/project/serve'))
    connection=connect_business(root)
    database='codex_bizcode_test_'+uid().replace('-','')
    owner=uid()
    try:
        with connection.cursor() as c:
            c.execute(f'CREATE DATABASE `{database}` CHARACTER SET utf8mb4')
            c.execute(f'USE `{database}`')
            c.execute('CREATE TABLE dics(id BIGINT UNSIGNED AUTO_INCREMENT PRIMARY KEY,`key` VARCHAR(255),is_sys BOOLEAN) ENGINE=InnoDB')
            c.execute('CREATE TABLE dic_items(id BIGINT UNSIGNED AUTO_INCREMENT PRIMARY KEY,dic_id BIGINT UNSIGNED,dic_key VARCHAR(255),`key` VARCHAR(255),lang_type TINYINT,value VARCHAR(255),label VARCHAR(255),description VARCHAR(255),is_int BOOLEAN,is_sys BOOLEAN,sort INT,created_at TIMESTAMP NULL,updated_at TIMESTAMP NULL) ENGINE=InnoDB')
            c.execute("INSERT INTO dics(`key`,is_sys) VALUES('BIZ_CODE',1)")
            for lang,label in ((1,ENTRY['zh']),(2,'')):
                c.execute('INSERT INTO dic_items(dic_id,dic_key,`key`,lang_type,value,label,is_int,is_sys) VALUES(1,%s,%s,%s,%s,%s,1,1)',('BIZ_CODE',ENTRY['key'],lang,ENTRY['value'],label))
        connection.commit()
        inspected=inspect_database(connection,[ENTRY])
        sql=generate_sql(inspected,TRANSLATIONS)
        for _ in range(2):
            with connection.cursor() as c:
                for statement in sql.split(';'):
                    if statement.strip():c.execute(statement)
        with connection.cursor() as c:
            c.execute('SELECT label FROM dic_items ORDER BY lang_type')
            assert [r['label'] for r in c.fetchall()]==[ENTRY['zh'],TRANSLATIONS[0]['text'],TRANSLATIONS[1]['text']]
        path=tmp_path/'app/Consts';path.mkdir(parents=True)
        (path/'BizCode.php').write_text(SOURCE,encoding='utf-8')
        (path/'DicItemLangType.php').write_text('/** @label 中文 */ case ZH=1; /** @label 英语 */ case EN=2; /** @label 阿拉伯文 */ case AR=3;',encoding='utf-8')
        env=dotenv_values(root/'.env')
        (tmp_path/'.env').write_text('\n'.join(f'{k}={json.dumps(env.get(k) or "")}' for k in ('DB_HOST','DB_PORT','DB_USERNAME','DB_PASSWORD'))+f'\nDB_DATABASE={database}\n',encoding='utf-8')
        skill=Bizcode(tmp_path,owner)
        with pytest.raises(ValueError,match='不存在'):skill.execute('bizcode_inspect',dict(keys=['INVENTED']))
        snapshot=skill.execute('bizcode_inspect',dict(keys=[ENTRY['key']]))
        with connection.cursor() as c:c.execute("UPDATE dic_items SET label='变化' WHERE lang_type=3")
        connection.commit()
        with pytest.raises(ValueError,match='变化'):skill.execute('bizcode_generate_sql',dict(inspectionId=snapshot['inspectionId'],translations=[]))
        snapshot=skill.execute('bizcode_inspect',dict(keys=[ENTRY['key']]))
        artifact=skill.execute('bizcode_generate_sql',dict(inspectionId=snapshot['inspectionId'],translations=[]))
        assert artifact['sqlExecuted'] is False and Path(artifact['file']).is_file()
        with connection.cursor() as c:c.execute('INSERT INTO dic_items SELECT NULL,dic_id,dic_key,`key`,lang_type,value,label,description,is_int,is_sys,sort,created_at,updated_at FROM dic_items WHERE lang_type=3')
        connection.commit()
        with pytest.raises(ValueError,match='重复'):inspect_database(connection,[ENTRY])
    finally:
        with connection.cursor() as c:c.execute(f'DROP DATABASE IF EXISTS `{database}`')
        connection.close()
        import shutil
        shutil.rmtree(ARTIFACT_ROOT/owner,ignore_errors=True)
