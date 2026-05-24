import random
import datetime
from database.db import connect_db, clear_attendance

def _should_skip_insert(cursor, date_str, name):
    # helper: avoid duplicate entry for same person+date
    cursor.execute("SELECT 1 FROM attendance WHERE date=%s AND name=%s LIMIT 1", (date_str, name))
    return cursor.fetchone() is not None

def seed_attendance(clear_existing: bool = False):
    """Generates mock attendance data for the last 60 days.

    If `clear_existing` is True, the existing attendance table will be cleared first.
    Returns the number of records inserted (int) or None on failure.
    """
    conn = connect_db()
    if not conn:
        print("Failed to connect to database.")
        return None

    cursor = conn.cursor()

    if clear_existing:
        try:
            cleared = clear_attendance()
            print(f"Cleared {cleared} existing records before seeding.")
            conn = connect_db()  # reconnect because clear_attendance closed it
            cursor = conn.cursor()
        except Exception:
            pass

    names = ['bhanu', 'rohit', 'virat', 'shubman', 'rahul', 'pant', 'hardik', 'bumrah']
    today = datetime.date.today()
    records_count = 0

    print(f"Generating data for {len(names)} people over the last 60 days...")

    for i in range(60):
        current_date = today - datetime.timedelta(days=i)
        date_str = str(current_date)

        if current_date.weekday() == 6:
            continue

        present_count = random.randint(4, len(names))
        present_today = random.sample(names, present_count)

        for name in present_today:
            if _should_skip_insert(cursor, date_str, name):
                continue
            hour = random.randint(8, 9)
            minute = random.randint(0, 59) if hour == 9 else random.randint(30, 59)
            second = random.randint(0, 59)
            time_str = f"{hour:02d}:{minute:02d}:{second:02d}"

            query = "INSERT INTO attendance (name, date, time) VALUES (%s, %s, %s)"
            cursor.execute(query, (name, date_str, time_str))
            records_count += 1

    conn.commit()
    cursor.close()
    conn.close()
    print(f"Successfully inserted {records_count} mock records!")
    return records_count

if __name__ == "__main__":
    n = seed_attendance()
    if n is not None:
        print(f"Inserted {n} records.")
