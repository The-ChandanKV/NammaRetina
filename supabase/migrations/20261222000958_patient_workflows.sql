alter table public.patients
  add column mrn text,
  add column diabetes_type text,
  add column diabetes_years integer check (diabetes_years between 0 and 150),
  add column hba1c numeric check (hba1c between 0 and 100),
  add column revision integer not null default 1,
  add column archived_at timestamptz,
  add column merged_into bigint,
  add foreign key (org_id, merged_into) references public.patients(org_id,patient_id);
create unique index patient_record_number on public.patients(org_id,lower(mrn))
  where mrn is not null and merged_into is null;

alter table public.reports
  add column eye text check (eye in ('Left','Right')),
  add column camera text,
  add column model_sha256 text,
  add column probabilities jsonb,
  add column submission_id uuid unique;

create or replace view public.visible_patients with (security_invoker=true) as
select u.user_id as viewer_id,p.*
from public.user_roles u join public.patients p using(org_id)
where p.archived_at is null and u.active and
  (u.role='admin' or (u.role='doctor' and u.user_id=p.assigned_doctor_id));

create or replace view public.visible_reports with (security_invoker=true) as
select p.viewer_id,r.*,p.revision as patient_revision
from public.visible_patients p join public.reports r using(org_id,patient_id);

create table public.report_versions (
  version_id bigint generated always as identity primary key,
  org_id bigint not null,
  report_id bigint not null,
  signed_by uuid not null,
  signed_at timestamptz not null,
  snapshot jsonb not null,
  pdf_key text not null unique,
  pdf_sha256 text not null,
  foreign key (org_id,report_id) references public.reports(org_id,report_id),
  foreign key (org_id,signed_by) references public.user_roles(org_id,user_id)
);
create index versions_by_report on public.report_versions(org_id,report_id,version_id desc);
alter table public.report_versions enable row level security;
revoke all on public.report_versions from public,anon,authenticated,service_role;
grant select,insert on public.report_versions to service_role;
grant usage on sequence public.report_versions_version_id_seq to service_role;

-- Serialize concurrent edits and keep changes and audit rows in one transaction.
create function public.change_patient(actor uuid, source_id bigint, expected_revision integer,
    operation text, fields jsonb, target_id bigint) returns bigint
language plpgsql security invoker set search_path = public, pg_temp as $$
declare
  member public.user_roles%rowtype;
  original public.patients%rowtype;
begin
  select * into strict member from public.user_roles where user_id=actor and active;
  if operation not in ('edit','archive','restore','merge') or
      (operation <> 'edit' and member.role <> 'admin') then
    raise exception 'Access denied';
  end if;
  perform 1 from patients where org_id=member.org_id and patient_id in (source_id,target_id)
    order by patient_id for update;
  select * into strict original from patients where patient_id=source_id and org_id=member.org_id
    and revision=expected_revision and merged_into is null
    and (archived_at is not null)=(operation='restore')
    and (member.role='admin' or (member.role='doctor' and assigned_doctor_id=actor));
  if operation='edit' then
    update patients set name=fields->>'name',age=(fields->>'age')::integer,
      gender=fields->>'gender',diabetes_history=fields->>'diabetes_history',
      mrn=fields->>'mrn',diabetes_type=fields->>'diabetes_type',
      diabetes_years=(fields->>'diabetes_years')::integer,hba1c=(fields->>'hba1c')::numeric,
      revision=revision+1 where patient_id=source_id;
  else
    if operation='merge' then
      if target_id=source_id or not exists(select 1 from patients where org_id=member.org_id
          and patient_id=target_id and archived_at is null
          and revision=(fields->>'target_revision')::integer) then
        raise exception 'Invalid merge destination';
      end if;
      update reports set patient_id=target_id where patient_id=source_id;
      update progression set patient_id=target_id where patient_id=source_id;
      update patients set revision=revision+1 where patient_id=target_id;
      insert into audit_events(org_id,user_id,action,patient_id,record_ids)
        values(member.org_id,actor,'merge_destination',target_id,array[source_id]);
    end if;
    update patients set archived_at=case when operation='restore' then null else now() end,
      merged_into=case when operation='merge' then target_id end, assigned_doctor_id=null,
      revision=revision+1 where patient_id=source_id;
  end if;
  insert into audit_events(org_id,user_id,action,patient_id)
    values(member.org_id,actor,operation,source_id);
  return source_id;
end $$;

create function public.save_screening(actor uuid, existing_id bigint, demographics jsonb,
    exam jsonb, submission uuid) returns jsonb
language plpgsql security invoker set search_path = public, pg_temp as $$
declare
  member public.user_roles%rowtype;
  pid bigint;
  rid bigint;
begin
  select * into strict member from user_roles where user_id=actor and active and role in ('admin','doctor');
  if submission is null then raise exception 'Missing submission'; end if;
  perform pg_advisory_xact_lock(hashtextextended(submission::text,0));
  select report_id,patient_id into rid,pid from visible_reports where viewer_id=actor and submission_id=submission;
  if found then return jsonb_build_object('patient_id',pid,'report_id',rid,'replayed',true); end if;
  if existing_id is null then
    insert into patients(org_id,assigned_doctor_id,name,age,gender,diabetes_history,mrn,diabetes_type,diabetes_years,hba1c)
    values(member.org_id,case when member.role='doctor' then actor end,demographics->>'name',
      (demographics->>'age')::integer,demographics->>'gender',demographics->>'diabetes_history',
      demographics->>'mrn',demographics->>'diabetes_type',(demographics->>'diabetes_years')::integer,
      (demographics->>'hba1c')::numeric) returning patient_id into pid;
  else
    select patient_id into strict pid from patients where patient_id=existing_id and org_id=member.org_id
      and archived_at is null and (member.role='admin' or assigned_doctor_id=actor) for update;
  end if;
  insert into reports(org_id,patient_id,date,image_path,heatmap_path,severity,confidence,
      recommendation,llm_summary,eye,camera,model_sha256,probabilities,submission_id)
    values(member.org_id,pid,(exam->>'date')::date,exam->>'image_path',exam->>'heatmap_path',
      (exam->>'severity')::integer,(exam->>'confidence')::float8,exam->>'recommendation','(pending)',
      exam->>'eye',exam->>'camera',exam->>'model_sha256',exam->'probabilities',submission)
    returning report_id into rid;
  insert into audit_events(org_id,user_id,action,patient_id,report_id,ip,user_agent)
    values(member.org_id,actor,'upload',pid,rid,(exam->>'ip')::inet,exam->>'agent');
  return jsonb_build_object('patient_id',pid,'report_id',rid,'replayed',false);
end $$;

revoke execute on function public.change_patient(uuid,bigint,integer,text,jsonb,bigint),
  public.save_screening(uuid,bigint,jsonb,jsonb,uuid) from public,anon,authenticated;
grant execute on function public.change_patient(uuid,bigint,integer,text,jsonb,bigint),
  public.save_screening(uuid,bigint,jsonb,jsonb,uuid) to service_role;

-- A signed copy may only be attached to the same patient revision that was reviewed.
create function public.validate_review() returns trigger language plpgsql
security invoker set search_path = public, pg_temp as $$
begin
  perform 1 from reports r join patients p using(org_id,patient_id)
    join user_roles u using(org_id)
    where r.report_id=new.report_id and r.org_id=new.org_id
      and u.user_id=new.signed_by and u.active and p.archived_at is null
      and (u.role='admin' or (u.role='doctor' and p.assigned_doctor_id=u.user_id))
      and p.patient_id=(new.snapshot->'patient'->>'patient_id')::bigint
      and p.revision=(new.snapshot->'patient'->>'revision')::integer
    for share of p,u;
  if not found then raise exception 'Patient or membership changed'; end if;
  return new;
end $$;
revoke execute on function public.validate_review() from public,anon,authenticated;
create trigger check_review before insert on public.report_versions
  for each row execute function public.validate_review();

create table public.request_limits (
  bucket text primary key,
  expires_at timestamptz not null,
  hits integer not null
);
create index request_expiration on public.request_limits(expires_at);
alter table public.request_limits enable row level security;
revoke all on public.request_limits from public,anon,authenticated;
grant select, insert, update, delete on public.request_limits to service_role;

create function public.consume_limit(bucket_key text, lifetime integer, maximum integer)
returns boolean language plpgsql security invoker set search_path=public,pg_temp as $$
declare used integer;
begin
  delete from request_limits where expires_at<=now();
  insert into request_limits values(bucket_key,now()+make_interval(secs=>lifetime),1)
  on conflict(bucket) do update set hits=request_limits.hits+1
  returning hits into used;
  return used<=maximum;
end $$;
revoke execute on function public.consume_limit(text,integer,integer) from public,anon,authenticated;
grant execute on function public.consume_limit(text,integer,integer) to service_role;
