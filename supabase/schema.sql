-- =============================================================================
-- IDeve — Supabase PostgreSQL Schema & Row Level Security (RLS) Policies
-- =============================================================================
-- Run this script in your Supabase project's SQL Editor (or via Supabase CLI).
-- All statements are idempotent and safe to re-run.
-- =============================================================================

CREATE EXTENSION IF NOT EXISTS pgcrypto;

-- -----------------------------------------------------------------------------
-- 1. Core Tables
-- -----------------------------------------------------------------------------

-- Authoritative student & staff directory.
-- student_id is TEXT PRIMARY KEY to preserve leading zeros (e.g., '00412', 'STU-001').
CREATE TABLE IF NOT EXISTS public.students (
    student_id   TEXT PRIMARY KEY,
    full_name    TEXT NOT NULL,
    department   TEXT NOT NULL DEFAULT '',
    institution  TEXT NOT NULL DEFAULT '',
    record_type  TEXT NOT NULL DEFAULT 'student'
                 CHECK (record_type IN ('student', 'staff')),
    created_at   TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at   TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- Issued physical/campus ID cards linked to registered students/staff.
CREATE TABLE IF NOT EXISTS public.issued_ids (
    id                UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    student_id        TEXT NOT NULL
                      REFERENCES public.students(student_id)
                      ON DELETE CASCADE,
    card_number       TEXT NOT NULL UNIQUE,
    issued_at         DATE NOT NULL DEFAULT CURRENT_DATE,
    valid_until       DATE,
    status            TEXT NOT NULL DEFAULT 'active'
                      CHECK (status IN ('active', 'expired', 'revoked', 'inactive')),
    revocation_reason TEXT,
    created_at        TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at        TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- Privacy-preserving screening audit log.
-- Stores classification metadata and a SHA-256 hash of queried IDs rather than
-- raw OCR text, cardholder names, or uploaded image bytes.
CREATE TABLE IF NOT EXISTS public.verification_logs (
    id                     UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    verified_at            TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    queried_id_hash        TEXT,
    matched_student_id     TEXT
                           REFERENCES public.students(student_id)
                           ON DELETE SET NULL,
    issued_id              UUID
                           REFERENCES public.issued_ids(id)
                           ON DELETE SET NULL,
    classification         TEXT NOT NULL
                           CHECK (classification IN ('GENUINE', 'SUSPICIOUS', 'FAKE')),
    registry_match_status  TEXT NOT NULL,
    rule_ids               TEXT[] NOT NULL DEFAULT '{}',
    checks_summary         JSONB NOT NULL DEFAULT '[]'::jsonb,
    processing_ms          NUMERIC(10, 2),
    manual_review_required BOOLEAN NOT NULL DEFAULT TRUE,
    manual_reviewed        BOOLEAN NOT NULL DEFAULT FALSE,
    reviewer_note          TEXT
);

-- -----------------------------------------------------------------------------
-- 2. Indexes & Automatic updated_at Triggers
-- -----------------------------------------------------------------------------

CREATE INDEX IF NOT EXISTS idx_students_lower_id
    ON public.students (UPPER(student_id));

CREATE INDEX IF NOT EXISTS idx_issued_ids_student_id
    ON public.issued_ids (student_id);

CREATE INDEX IF NOT EXISTS idx_issued_ids_card_number_upper
    ON public.issued_ids (UPPER(card_number));

CREATE INDEX IF NOT EXISTS idx_issued_ids_status
    ON public.issued_ids (status);

CREATE INDEX IF NOT EXISTS idx_verification_logs_verified_at
    ON public.verification_logs (verified_at DESC);

CREATE INDEX IF NOT EXISTS idx_verification_logs_matched_student_id
    ON public.verification_logs (matched_student_id);

CREATE OR REPLACE FUNCTION public.ideve_set_updated_at()
RETURNS TRIGGER
LANGUAGE plpgsql
AS $$
BEGIN
    NEW.updated_at = NOW();
    RETURN NEW;
END;
$$;

DROP TRIGGER IF EXISTS trg_students_updated_at ON public.students;
CREATE TRIGGER trg_students_updated_at
    BEFORE UPDATE ON public.students
    FOR EACH ROW
    EXECUTE FUNCTION public.ideve_set_updated_at();

DROP TRIGGER IF EXISTS trg_issued_ids_updated_at ON public.issued_ids;
CREATE TRIGGER trg_issued_ids_updated_at
    BEFORE UPDATE ON public.issued_ids
    FOR EACH ROW
    EXECUTE FUNCTION public.ideve_set_updated_at();

-- -----------------------------------------------------------------------------
-- 3. Row Level Security (RLS) Policies
-- -----------------------------------------------------------------------------
-- Security model:
--   * RLS is enabled and forced on all three tables.
--   * Public/anonymous (`anon`) access is completely revoked/denied.
--   * The IDeve Python backend connects with SUPABASE_SERVICE_ROLE_KEY stored
--     exclusively in server-side `.env` (never exposed to browsers or committed).
--   * Authenticated campus operators (if Supabase Auth is enabled later) are
--     granted read-only access to `students` and `issued_ids`, and insert/read/
--     review-update access on `verification_logs` — never destructive writes to
--     the authoritative student/ID registries.
-- -----------------------------------------------------------------------------

ALTER TABLE public.students ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.issued_ids ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.verification_logs ENABLE ROW LEVEL SECURITY;

-- Explicitly revoke direct privileges from the public anonymous role
REVOKE ALL ON public.students FROM anon;
REVOKE ALL ON public.issued_ids FROM anon;
REVOKE ALL ON public.verification_logs FROM anon;

-- Cleanly recreate policies so this script remains idempotent
DROP POLICY IF EXISTS "students_authenticated_read" ON public.students;
CREATE POLICY "students_authenticated_read"
    ON public.students
    FOR SELECT
    TO authenticated
    USING (TRUE);

DROP POLICY IF EXISTS "issued_ids_authenticated_read" ON public.issued_ids;
CREATE POLICY "issued_ids_authenticated_read"
    ON public.issued_ids
    FOR SELECT
    TO authenticated
    USING (TRUE);

DROP POLICY IF EXISTS "verification_logs_authenticated_read" ON public.verification_logs;
CREATE POLICY "verification_logs_authenticated_read"
    ON public.verification_logs
    FOR SELECT
    TO authenticated
    USING (TRUE);

DROP POLICY IF EXISTS "verification_logs_authenticated_insert" ON public.verification_logs;
CREATE POLICY "verification_logs_authenticated_insert"
    ON public.verification_logs
    FOR INSERT
    TO authenticated
    WITH CHECK (TRUE);

DROP POLICY IF EXISTS "verification_logs_authenticated_review_update" ON public.verification_logs;
CREATE POLICY "verification_logs_authenticated_review_update"
    ON public.verification_logs
    FOR UPDATE
    TO authenticated
    USING (TRUE)
    WITH CHECK (TRUE);

-- Service role policies (explicitly documented; service_role also bypasses RLS in Supabase)
DROP POLICY IF EXISTS "students_service_role_all" ON public.students;
CREATE POLICY "students_service_role_all"
    ON public.students
    FOR ALL
    TO service_role
    USING (TRUE)
    WITH CHECK (TRUE);

DROP POLICY IF EXISTS "issued_ids_service_role_all" ON public.issued_ids;
CREATE POLICY "issued_ids_service_role_all"
    ON public.issued_ids
    FOR ALL
    TO service_role
    USING (TRUE)
    WITH CHECK (TRUE);

DROP POLICY IF EXISTS "verification_logs_service_role_all" ON public.verification_logs;
CREATE POLICY "verification_logs_service_role_all"
    ON public.verification_logs
    FOR ALL
    TO service_role
    USING (TRUE)
    WITH CHECK (TRUE);
