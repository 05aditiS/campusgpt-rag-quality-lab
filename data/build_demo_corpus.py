"""Create the original, fictional university policy corpus shipped with the lab."""
from pathlib import Path

DOCS = {
"01_registration": ("Semester registration", [
"Students must complete semester registration by the end of teaching week 1. Late registration is allowed through teaching week 2 after approval from the academic office.",
"Students with unsettled tuition balances must arrange an instalment plan before registering. Registration status is shown in the student portal.",
"Course additions and drops are allowed during teaching week 2. After that period, students must request a formal withdrawal."]),
"02_attendance": ("Attendance policy", [
"Students must maintain at least 75 percent attendance in each course to be eligible for the final examination. Approved medical leave does not automatically waive the attendance requirement.",
"Students whose attendance falls between 65 and 74 percent may petition the academic office for condonation. Attendance below 65 percent cannot be condoned.",
"Laboratory sessions are counted separately from lectures. Students can review their recorded attendance in the student portal."]),
"03_examinations": ("Final examinations", [
"Students must carry their university identity card and exam hall ticket to each final examination. Entry is denied without both documents.",
"Students should arrive 20 minutes before the scheduled examination. Mobile phones and smartwatches must be left outside the exam hall.",
"Exam hall allocations are published on the examination portal three working days before the exam period. Students may request an accessible seating arrangement through the accessibility office."]),
"04_reassessment": ("Reassessment and revaluation", [
"Students may apply for revaluation within 7 calendar days of result publication. The revaluation application fee is 400 credits per course.",
"A student who fails a course may register for the supplementary examination during the next announced supplementary window. Supplementary registration is separate from revaluation.",
"The revised mark after revaluation replaces the original mark even if it is lower. Revaluation results are communicated through the examination portal."]),
"05_grading": ("Grading and academic standing", [
"A course is passed when the student earns at least 40 percent in the final combined assessment. A score of 90 percent or above corresponds to an A plus grade.",
"The semester grade point average is weighted by the credit value of each completed course. Failed courses contribute zero grade points until a passing grade replaces them.",
"Students with a cumulative grade point average below 5.0 are placed on academic probation. The academic advisor prepares a recovery plan with the student."]),
"06_merit_scholarship": ("Merit scholarship", [
"The merit scholarship requires a cumulative grade point average of at least 8.5 and no active course failures. Eligible students receive a 25 percent tuition reduction.",
"Scholarship renewal is evaluated at the end of each academic year. Students must submit the renewal application by 30 June.",
"The merit scholarship cannot be combined with another tuition reduction. Students may accept the larger award if they qualify for two tuition schemes."]),
"07_financial_aid": ("Need-based financial assistance", [
"Need-based assistance applications require an income declaration and supporting financial documents. Applications close on 15 August each academic year.",
"Approved applicants may receive a tuition grant based on assessed financial need. Award decisions are delivered privately through the financial aid portal.",
"Students may appeal an unsuccessful financial aid decision within 10 working days. Emergency meal vouchers are managed separately by student welfare."]),
"08_tuition": ("Tuition and instalments", [
"The tuition instalment plan divides the semester fee into three equal payments. Students request an instalment plan through the finance office before semester registration.",
"Payment receipts become available in the finance portal within two working days. Students should report duplicate payments to the finance office.",
"A refund for voluntary withdrawal follows the published refund schedule. The finance office provides the applicable schedule on request."]),
"09_library": ("Library borrowing", [
"Undergraduate students may borrow up to 4 books at a time for 14 days. Each physical book can be renewed once if another reader has not reserved it.",
"Overdue physical books incur a charge of 2 credits per day per book. Reference-only material cannot be removed from the library.",
"Students must report a lost book at the circulation desk. A replacement copy or the replacement cost is required."]),
"10_library_spaces": ("Library study spaces", [
"Group study rooms may be booked for up to 2 hours per day through the library portal. Rooms are released if nobody arrives within 15 minutes of the booking.",
"The silent reading room is reserved for individual study. Food and voice calls are not permitted in the silent reading room.",
"The library computer lab permits academic use without a room reservation. Students must sign out of shared computers before leaving."]),
"11_hostel": ("Residence hall rules", [
"Residence hall residents must return by 10 p.m. unless they have approved late-entry permission. Overnight guests are not permitted in student rooms.",
"Students may request late-entry permission through the residence supervisor before leaving campus. Emergency entry requests are handled by the residence desk.",
"Residence hall room changes require written approval from the residence supervisor. Shared kitchen equipment must be cleaned after use."]),
"12_hostel_maintenance": ("Residence maintenance", [
"Residents report plumbing, electrical and furniture problems through the housing maintenance portal. Urgent water leaks should be reported directly to the residence desk.",
"Routine maintenance requests are acknowledged within 2 working days. Repairs may take longer if replacement parts are required.",
"Residents must not attempt electrical repairs themselves. Maintenance staff will notify residents before entering a room for non-emergency repairs."]),
"13_placements": ("Campus placement eligibility", [
"Students must have a cumulative grade point average of at least 7.0 and no active course failures to join the standard campus placement pool. Individual employers may impose stricter eligibility rules.",
"Placement registration opens in the penultimate academic year. Students must complete their placement profile and upload a current resume.",
"Students must attend the mandatory career orientation before applying to campus recruiters. Offer acceptance is recorded in the career portal."]),
"14_internship": ("Internship approval", [
"Students must submit an internship approval form at least 10 working days before the internship begins. Approval requires a faculty supervisor and an offer letter.",
"An academic internship must last at least 6 weeks to receive elective credit. Students must submit an internship report and supervisor assessment.",
"Students undertaking internships during teaching weeks must arrange their coursework with the academic office. Internship credit is not granted automatically."]),
"15_projects": ("Final-year capstone projects", [
"Final-year capstone teams consist of 2 to 4 students. Each team must nominate one faculty mentor before the proposal deadline.",
"The capstone assessment includes a proposal review, interim review and final demonstration. Teams must maintain a project log throughout the semester.",
"Students must disclose external tools, datasets and code used in the capstone report. Plagiarised work is referred to the academic integrity committee."]),
"16_integrity": ("Academic integrity", [
"All submitted work must acknowledge copied material and externally generated content. Undisclosed copying may result in academic misconduct proceedings.",
"Students may use assistive AI tools only where the course instructor permits their use. Permitted AI use must be described in the submission.",
"Students suspected of misconduct receive written notice and may respond before the committee makes a decision. Appeals are submitted to the academic registrar."]),
"17_id_cards": ("Student identity cards", [
"Lost student identity cards must be reported to campus security promptly. A replacement identity card costs 150 credits.",
"Students request a replacement identity card using the student services portal. The replacement card is normally ready within 3 working days.",
"The identity card is required for library borrowing and access to restricted campus facilities. Cards must not be shared with another person."]),
"18_it_accounts": ("Campus IT accounts", [
"Students can reset their campus account password through the self-service password reset portal. If the recovery email is unavailable, the IT helpdesk verifies the student's identity.",
"Campus accounts require multifactor authentication for access outside campus. Students should not share passwords or approval codes.",
"An inactive campus account is disabled 90 days after programme completion. Students must export their personal academic files before deactivation."]),
"19_accessibility": ("Accessibility accommodations", [
"Students requesting examination accommodations should contact the accessibility office at least 14 days before the exam period. Requests include relevant supporting documentation.",
"Approved accommodations may include additional examination time or accessible seating. The accessibility office communicates approved arrangements to the examinations team.",
"Students may request temporary accommodations after an injury. Individual needs are reviewed confidentially."]),
"20_leave": ("Academic leave", [
"Students may request academic leave for medical or significant personal reasons through the academic office. Requests lasting more than 5 teaching days require supporting documentation.",
"Students approved for a full semester of academic leave must consult their advisor before enrolling again. Leave approval does not automatically extend scholarship eligibility.",
"Students should inform their course instructors of approved short leave. The academic office records the approved leave period."]),
"21_transcripts": ("Transcripts and certificates", [
"Official transcript requests are submitted through the registrar portal. Standard processing takes 5 working days after payment is confirmed.",
"A sealed paper transcript costs 200 credits per copy. Digital transcripts are issued through the registrar portal.",
"Students must resolve outstanding administrative holds before a degree certificate is released. Certificate collection instructions are provided by the registrar."]),
"22_transport": ("Campus transport", [
"Campus shuttle passes are available through the transport office. A monthly shuttle pass costs 300 credits.",
"The transport office publishes shuttle schedules at the start of each semester. Service changes are announced through the student portal.",
"Students must present their shuttle pass when boarding. Lost passes are replaced by the transport office after verification."]),
"23_sports": ("Sports facilities", [
"Students reserve outdoor sports courts through the recreation portal. A court booking may last up to 90 minutes.",
"The indoor fitness room requires completion of a safety induction before first use. Students must return borrowed sports equipment after each session.",
"Intercollegiate team trials are announced by the recreation office. Participation in a team is subject to the coach's selection."]),
"24_counselling": ("Student counselling", [
"Students may request confidential counselling appointments through the student wellbeing portal. An initial counselling appointment is free of charge.",
"Students who need to reschedule should notify the counselling office at least 24 hours before their appointment. Walk-in availability varies by week.",
"Counselling records are maintained separately from academic records. Staff explain confidentiality and its limits during the first appointment."]),
}
def main():
    target = Path(__file__).parent / "documents"
    target.mkdir(exist_ok=True)
    for doc_id, (title, paras) in DOCS.items():
        (target / f"{doc_id}.md").write_text(f"# {title}\n\n" + "\n\n".join(paras) + "\n", encoding="utf-8")
    print(f"Created {len(DOCS)} fictional policy documents.")
if __name__ == "__main__":
    main()
