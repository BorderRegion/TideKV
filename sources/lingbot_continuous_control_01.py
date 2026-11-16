"""Thirty-Hz actual pose changes, with semantic deduplication during holds."""


def yaw_at(t):
    assert 0<=t<=8
    if t<=1:return 0.0
    if t<=2.5:return .24*(t-1)/1.5
    if t<=3.5:return .24
    if t<=5.5:return .24-.48*(t-3.5)/2
    if t<=6.5:return -.24
    return -.24+.24*(t-6.5)/1.5


def timeline():
    result=[]
    for tick in range(241):
        t=tick/30;yaw=round(yaw_at(t),12)
        if not result or yaw!=result[-1][1]:result.append((t,yaw))
    return tuple(result)


def check():
    rows=timeline()
    assert len(rows)==151 and rows[0]==(0.0,0.0) and rows[-1]==(8.0,0.0)
    assert all(a[0]<b[0] and a[1]!=b[1] for a,b in zip(rows,rows[1:]))
    assert (2.5,.24) in rows and (5.5,-.24) in rows
    assert not any(2.5<t<=3.5 or 5.5<t<=6.5 for t,_ in rows)
    for period in [4,8]:
        positions=[]
        for i in range(114):
            if i<18 or (i-18)%period==0:
                if len(positions)==18:positions.pop(6)
                positions.append(i)
        assert positions[:6]==list(range(6)) and len(positions)==18 and min(positions[6:])>=18
    print('CPU continuous input passed:151real changes, stable holds deduplicated, both histories fully rolled over')


if __name__=='__main__':check()
