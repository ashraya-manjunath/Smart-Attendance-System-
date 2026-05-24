import pandas as pd
from database.db import fetch_all

rows = fetch_all()
if not rows:
    print('No rows to export')
else:
    df = pd.DataFrame(rows, columns=['id','name','date','time'])
    out = 'attendance_export.csv'
    df.to_csv(out, index=False)
    print('Exported', len(df), 'rows to', out)
