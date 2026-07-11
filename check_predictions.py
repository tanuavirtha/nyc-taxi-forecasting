"""
Comprehensive prediction accuracy checker — 30 test cases.
"""
import sys, os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import psycopg2
from app.model import predict

DB_CONFIG = {
    "dbname": "nyc_taxi_db", "user": "taxi_user",
    "password": os.getenv("DB_PASSWORD", ""), "host": "localhost"
}

TESTS = [
    # ── CORE MIDTOWN TESTS ──
    (161, '2025-03-14', 18, False),   # Friday rush
    (161, '2025-03-15', 18, False),   # Saturday same hour
    (161, '2025-03-14',  3, False),   # 3am same zone
    (161, '2025-03-14',  8, False),   # Morning rush
    (161, '2025-06-20', 17, False),   # Summer Friday
    (161, '2025-06-22', 17, False),   # Summer Sunday

    # ── TIMES SQUARE ──
    (230, '2025-03-14', 12, False),   # Weekday noon
    (230, '2025-02-14', 20, False),   # Valentine's evening
    (230, '2025-07-04', 20, True),    # July 4th holiday

    # ── AIRPORTS ──
    (132, '2025-05-20',  9, False),   # JFK morning
    (132, '2025-01-13',  6, False),   # JFK early morning
    (132, '2025-01-13', 22, False),   # JFK late night
    (138, '2025-03-10', 16, False),   # LaGuardia afternoon

    # ── WEEKDAY VS WEEKEND ──
    (48,  '2025-04-18', 18, False),   # Clinton East Friday
    (48,  '2025-04-19', 18, False),   # Clinton East Saturday
    (48,  '2025-03-14',  9, False),   # Clinton East weekday morning

    # ── HOLIDAYS ──
    (107, '2025-05-26', 14, True),    # Memorial Day
    (107, '2025-05-23', 14, False),   # Normal Friday same zone
    (161, '2025-01-01',  2, True),    # New Year's Day 2am
    (161, '2025-11-27', 10, True),    # Thanksgiving morning

    # ── VARIOUS ZONES ──
    (170, '2025-02-03',  9, False),   # Murray Hill Monday
    (141, '2025-03-17', 12, False),   # Lenox Hill Monday noon
    (162, '2025-08-01', 18, False),   # Midtown East August
    (107, '2025-03-21', 17, False),   # Gramercy Friday eve
    (263, '2025-05-10', 15, False),   # Yorkville Saturday

    # ── SEASONAL ──
    (161, '2025-01-06',  8, False),   # January Monday morning
    (161, '2025-04-15', 12, False),   # Spring Tuesday noon
    (161, '2025-07-15', 18, False),   # Summer Tuesday rush
    (161, '2025-08-29', 17, False),   # Late August Friday

    # ── NIGHT OWL ──
    (230, '2025-03-15',  1, False),   # Times Sq Saturday 1am
]

conn = psycopg2.connect(**DB_CONFIG)

def get_actual(zone, date, hour):
    cur = conn.cursor()
    cur.execute(
        'SELECT demand FROM zone_hour_demand WHERE location_id=%s AND pickup_date=%s AND pickup_hour=%s LIMIT 1',
        (zone, date, hour)
    )
    row = cur.fetchone()
    cur.close()
    return row[0] if row else None

print(f"\n{'Zone':<6} {'Date':<12} {'Hr':<4} {'Hol':<4} {'Pred':<8} {'Actual':<8} {'Err%':<8} Status")
print('-' * 65)

total_err = 0
good = ok = off = nd = 0
results = []

for zone, date, hour, hol in TESTS:
    result = predict(conn, zone, date, hour, is_holiday=hol)
    pred   = result['predicted_demand']
    actual = get_actual(zone, date, hour)
    hstr   = 'Y' if hol else 'N'

    if actual is not None:
        err    = abs(pred - actual) / max(actual, 1) * 100
        total_err += err
        status = 'GOOD' if err < 25 else 'OK' if err < 40 else 'OFF'
        if status=='GOOD': good+=1
        elif status=='OK': ok+=1
        else: off+=1
        results.append((zone, date, hour, hstr, pred, actual, round(err,1), status))
        print(f"{zone:<6} {date:<12} {hour:<4} {hstr:<4} {pred:<8} {actual:<8} {round(err,1):<8} {status}")
    else:
        nd += 1
        print(f"{zone:<6} {date:<12} {hour:<4} {hstr:<4} {pred:<8} {'NO DATA':<8} {'—':<8} —")

valid = good+ok+off
print(f"\n{'='*65}")
print(f"SUMMARY — {valid} predictions verified against real 2025 TLC data")
print(f"{'='*65}")
print(f"✅ GOOD (<25% error) : {good}/{valid}  ({round(good/valid*100)}%)")
print(f"⚠️  OK   (25-40%)    : {ok}/{valid}  ({round(ok/valid*100)}%)")
print(f"❌ OFF  (>40%)       : {off}/{valid}  ({round(off/valid*100)}%)")
print(f"📊 No data           : {nd}")
if valid:
    print(f"📈 Average error     : {round(total_err/valid, 1)}%")

conn.close()
