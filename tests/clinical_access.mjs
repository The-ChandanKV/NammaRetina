// From the project root, install the isolated test dependency with
// npm install --prefix .venv/access-check @electric-sql/pglite@0.6.4
import { createRequire } from "node:module";
const { PGlite } = createRequire(
  new URL("../.venv/access-check/package.json", import.meta.url),
)("@electric-sql/pglite");
import fs from "node:fs";
import assert from "node:assert/strict";
const db = new PGlite();
const id = (n) => "00000000-0000-0000-0000-00000000000" + n;
try {
  await db.exec(`create role anon; create role authenticated; create role service_role bypassrls;
create table user_roles(user_id uuid primary key,role text);
create table patients(patient_id bigint primary key);
create table reports(report_id bigint primary key,patient_id bigint,date date);
create table progression(progression_id bigint primary key, patient_id bigint);
insert into user_roles values ('${id(1)}','admin'),('${id(2)}','doctor'),('${id(3)}','doctor');
insert into patients values (1),(2);
insert into reports values (1,1,now()),(2,2,now());
grant all on all tables in schema public to service_role;`);
  await db.exec(
    fs.readFileSync(
      "supabase/migrations/20261221170739_clinical_access.sql",
      "utf8",
    ),
  );
  const visible = async (n) =>
    (
      await db.query(
        "select report_id::int id from visible_reports where viewer_id=$1 order by report_id",
        [id(n)],
      )
    ).rows.map((r) => r.id);
  assert.deepEqual(await visible(1), [1, 2]);
  assert.deepEqual(await visible(2), []);
  await db.exec(`insert into organizations(name) values ('Other');
insert into user_roles(user_id,org_id,role) values ('${id(4)}',2,'admin');
insert into patients(patient_id,org_id) values(3,2);
insert into reports(report_id,patient_id,org_id) values(3,3,2);
update user_roles set active=true;
update patients set assigned_doctor_id='${id(2)}' where patient_id=1;`);
  await assert.rejects(
    db.exec(
      `update patients set assigned_doctor_id='${id(2)}' where patient_id=3`,
    ),
    (e) => e.code === "23503",
  );
  await db.exec("set role service_role");
  assert.deepEqual(await visible(1), [1, 2]);
  assert.deepEqual(await visible(2), [1]);
  assert.deepEqual(await visible(3), []);
  assert.deepEqual(await visible(4), [3]);
  await db.exec("insert into audit_events(action) values('read')");
  for (const cmd of [
    "update audit_events set action='gone'",
    "delete from audit_events",
    "truncate audit_events",
  ])
    await assert.rejects(db.exec(cmd), (e) => e.code === "42501");
  await db.exec(`update user_roles set active=false where user_id='${id(2)}'`);
  assert.deepEqual(await visible(2), []);
  assert.equal(
    (
      await db.query(
        "select session_version::int v from user_roles where user_id=$1",
        [id(2)],
      )
    ).rows[0].v,
    3,
  );
  for (const role of ["anon", "authenticated"]) {
    await db.exec("reset role; set role " + role);
    for (const table of [
      "user_roles",
      "patients",
      "reports",
      "progression",
      "visible_patients",
      "visible_reports",
      "audit_events",
    ])
      await assert.rejects(
        db.exec("select * from " + table),
        (e) => e.code === "42501",
      );
  }
  console.log(
    "Postgres migration, assignments, isolation, revocation, grants, audit append-only passed",
  );
} catch (e) {
  console.error(e.message, e.code);
  process.exitCode = 1;
} finally {
  await db.close();
}
