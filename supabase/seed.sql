-- =============================================================================
-- IDeve — Synthetic Demo Seed Data for Supabase PostgreSQL
-- =============================================================================
-- Run AFTER supabase/schema.sql (or run `python scripts/seed_supabase.py`).
-- All records are 100% synthetic demo data matching data/demo_registry.csv.
-- =============================================================================

INSERT INTO public.students (student_id, full_name, department, institution, record_type)
VALUES
    ('STU-001', 'Aarav Menon', 'Information Technology', 'Crestview Institute of Technology', 'student'),
    ('STU-002', 'Diya Kapoor', 'Computer Science', 'Crestview Institute of Technology', 'student'),
    ('STU-003', 'Karthik Subramanian', 'Data Science', 'Crestview Institute of Technology', 'student'),
    ('STU-004', 'Neha Deshmukh', 'Electrical Engineering', 'Crestview Institute of Technology', 'student'),
    ('STU-005', 'Siddharth Rao', 'Mechanical Engineering', 'Crestview Institute of Technology', 'student'),
    ('00412', 'Rohan Kulkarni', 'Mechanical Engineering', 'Crestview Institute of Technology', 'student'),
    ('IDV-2026-001', 'Aarav Sharma', 'Computer Science', 'Crestview Institute of Technology', 'student'),
    ('IDV-2026-002', 'Priya Nair', 'Electronics Engineering', 'Crestview Institute of Technology', 'student'),
    ('STF-2026-101', 'Dr. Ananya Menon', 'Information Technology', 'Crestview Institute of Technology', 'staff'),
    ('STF-2025-102', 'Rajesh Verma', 'Campus Security', 'Crestview Institute of Technology', 'staff')
ON CONFLICT (student_id) DO UPDATE SET
    full_name   = EXCLUDED.full_name,
    department  = EXCLUDED.department,
    institution = EXCLUDED.institution,
    record_type = EXCLUDED.record_type;

INSERT INTO public.issued_ids (student_id, card_number, valid_until, status, revocation_reason)
VALUES
    ('STU-001', 'STU-001', '2027-08-31', 'active', NULL),
    ('STU-002', 'STU-002', '2027-08-31', 'active', NULL),
    ('STU-003', 'STU-003', '2027-08-31', 'active', NULL),
    ('STU-004', 'STU-004', '2027-08-31', 'revoked', 'Reported lost / replaced (synthetic demo record)'),
    ('STU-005', 'STU-005', '2025-06-30', 'expired', NULL),
    ('00412', '00412', '2027-06-30', 'active', NULL),
    ('IDV-2026-001', 'IDV-2026-001', '2027-06-30', 'active', NULL),
    ('IDV-2026-002', 'IDV-2026-002', '2027-06-30', 'active', NULL),
    ('STF-2026-101', 'STF-2026-101', '2028-12-31', 'active', NULL),
    ('STF-2025-102', 'STF-2025-102', '2026-01-15', 'inactive', NULL)
ON CONFLICT (card_number) DO UPDATE SET
    student_id        = EXCLUDED.student_id,
    valid_until       = EXCLUDED.valid_until,
    status            = EXCLUDED.status,
    revocation_reason = EXCLUDED.revocation_reason;
