from artwork import *


def decision_plot():
    def take(name):
        frame = pd.read_csv(home/'results'/(name+'.csv'), encoding='utf-8-sig',
                            dtype={'event':str,'layout':str,'station':str,'omitted_station':str},
                            keep_default_na=False)
        return frame[frame.mesh_m.eq(.5)].copy()

    p = Plate('S37',h=352,rows=2)
    intervals = take('intervals')
    steps = intervals[intervals.metric.eq('joint')].copy()
    assert steps.only_pair.eq(0).all()
    e = steps.to_ppm_exclusive.max()/2.
    edge = np.r_[steps.from_ppm_inclusive.to_numpy(),2*e]
    a = p.panel(0,0,left=39)
    y = steps.only_single.to_numpy()
    a.step(edge,np.r_[y,y[-1]],where='post',color=teal,ls=solid,lw=1.35,label='769 profiles')
    dot(a,[edge[-1]],[y[-1]],2,color=teal,marker='o',ms=3.9)
    ref(a,e,True,ls=dashes,lw=.93,label='Selected tolerance')
    a.text(e+10,18.35,f'{e:.4f} ppm',fontsize=8.6,color=grey,va='center')
    a.plot([e],[steps.loc[steps.from_ppm_inclusive.le(e),'only_single'].iloc[-1]],
           marker='^',ms=4.2,color=teal,zorder=4)
    axes(a,'Relative tolerance (ppm)','Events passing only with 6 m',
         [0,100,200,300,400,480],[15,16,17,18,19,20,21],(-10,491),(14.1,21.85))
    p.legend(a,2)
    p.data('event_counts',steps)

    proof = take('branch_events')
    box = take('branch_cases')
    cols = ['zero_hi_pct','outer_hi_pct','interior_lower_pct']
    kept = box.loc[box.coverage.eq(1)].copy()
    for key0 in cols:
        kept[key0] = kept[key0].astype(float)
    radii = kept.groupby(['event','layout'])[cols].max().reset_index()
    events = proof.merge(radii,on=['event','layout'],how='left',validate='one_to_one')
    ok = events[events.joint_lower.eq(1)].pivot(index='event',columns='layout',values='outer_hi_pct')
    ok.columns = ['pair_pct' if x=='2.5+6' else 'single_pct' for x in ok.columns]
    ok['common'] = ok.pair_pct.notna()
    ok = ok.sort_values(['common','single_pct'],ascending=[False,True])
    ok['position'] = np.arange(1,len(ok)+1)
    p.data('bounded_over_range',ok.reset_index())
    joint = ok[ok.common]
    assert len(joint)==20 and len(ok)==35 and ok.single_pct.notna().all()
    a = p.panel(0,1,left=41)
    ref(a,20.5,True,lw=.68,ls=dots)
    ref(a,1,color=rust)
    a.vlines(joint.position,joint.pair_pct,joint.single_pct,color=light,lw=.7)
    dot(a,ok.position,ok.single_pct,2,'6 m',ms=3.45)
    dot(a,joint.position,joint.pair_pct,3,'2.5 and 6 m',ms=3.2)
    axes(a,'Event within each passing set','Upper bound on radius (%)',
         [1,5,10,15,20,25,30,35],[.7,.8,.9,1],(0,36),(.66,1.045))
    p.legend(a,2,handlelength=1.2)
    a.text(27.9,.745,'6 m only',ha='center',fontsize=8.6,color=teal)

    change = events[events.joint_lower.lt(events.joint_upper)].sort_values('interior_lower_pct')
    assert len(change)==6 and change.layout.eq('6').all()
    p.data('change_of_decision',change[['event','station','zero_hi_pct','interior_lower_pct']])
    a = p.panel(1,0,left=39)
    x = np.arange(len(change))
    a.vlines(x,change.zero_hi_pct,change.interior_lower_pct,lw=.92,color='#90A6B4')
    dot(a,x,change.zero_hi_pct,0,'Upper at 0 ppm',ms=4.1)
    dot(a,x,change.interior_lower_pct,1,'Lower at 477 ppm',ms=4.1)
    ref(a,1,color=grey)
    a.set_xticks(x,change.station.tolist())
    axes(a,'Station','Radius bound (%)',None,[.5,1,1.5,2,2.5],(-.52,5.52),(.44,2.92))
    p.legend(a,2,handlelength=1.15,columnspacing=.9,handletextpad=.28)

    omit = take('omit_evaluation_station')
    omit = omit[omit.metric.eq('joint')]
    raw = omit[omit.omitted_station.eq('None')].difference_pp.iloc[0]
    group = take('groups')
    ave = group[group.metric.eq('joint') & group.by.eq('station')].difference_pp.mean()
    freq = omit[omit.omitted_station.ne('None')].groupby(
        ['n','difference','difference_pp']).size().reset_index(name='stations').sort_values('difference_pp')
    assert freq.stations.sum()==45
    freq['all_events_pp'] = raw
    freq['equal_stations_pp'] = ave
    p.data('leave_station_out',freq)
    a = p.panel(1,1,left=41)
    ref(a,raw,True,label='By event',color=navy,ls=dashes,lw=1.)
    ref(a,ave,True,label='By station',color=teal,ls=cross,lw=1.)
    a.vlines(freq.difference_pp,0,freq.stations,color=blue,lw=2.5)
    dot(a,freq.difference_pp,freq.stations,0,ms=4.3)
    for v in freq.itertuples():
        a.text(v.difference_pp,v.stations+1.45,str(int(v.stations)),ha='center',fontsize=8.6)
    axes(a,'6 m minus pair (percentage points)','Omitted stations',
         [30.,31.,32.,33.],[0,5,10,15,20,25,30],(29.47,33.6),(0,34.5))
    p.legend(a,2,columnspacing=.9,handlelength=1.85)
    p.done()


if __name__ == '__main__':
    decision_plot()
