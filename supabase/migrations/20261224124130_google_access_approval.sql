-- Persist the state of new Google access requests on the existing membership.
-- Existing memberships retain their role and active flag.
alter table public.user_roles
    add column email text,
    add column approval_status text not null default 'approved',
    add constraint user_roles_approval_status_check
        check (approval_status in ('pending', 'approved', 'rejected')),
    add constraint user_roles_approved_access_check
        check (not active or approval_status = 'approved');

update public.user_roles r
set email = lower(u.email)
from auth.users u
where u.id = r.user_id;

-- Legacy Google doctors disabled by the earlier clinical-access migration still
-- need their first review. Do not reopen accounts with explicit access decisions.
update public.user_roles r
set approval_status = 'pending'
from auth.users u
where u.id = r.user_id and not r.active and r.role = 'doctor'
  and u.email_confirmed_at is not null
  and exists (select 1 from auth.identities i where i.user_id = r.user_id and i.provider = 'google')
  and not exists (
      select 1 from public.audit_events a
      where a.subject_id = r.user_id and a.org_id = r.org_id
        and a.action in ('activate', 'deactivate', 'approve', 'reject')
  );

-- This table remains server-only. Browser users cannot review or grant access.
alter table public.user_roles enable row level security;
revoke all on public.user_roles from public, anon, authenticated;
grant select, insert, update on public.user_roles to service_role;
