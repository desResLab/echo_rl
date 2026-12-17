"""Fetal appointment template (one slot per hour on the half hour, 8:30-14:30). Usage: python fetal_schedule_fig.py OUT.pdf"""
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, numpy as np, sys
plt.rcParams.update({'font.family':'serif','font.serif':['cmr10','Computer Modern Roman','DejaVu Serif'],'mathtext.fontset':'cm','axes.formatter.use_mathtext':True,'pdf.fonttype':42})
fig,ax=plt.subplots(figsize=(6.4,4.8))
slots=[30+60*i for i in range(7)]           # 8:30 ... 14:30 (minutes after 8:00)
ax.bar(slots,[1]*7,width=8,color='#6a4ce2')
ticks=np.arange(0,511,30)
ax.set_xticks(ticks); ax.set_xticklabels([f'{8+t//60:02d}:{t%60:02d}' for t in ticks],rotation=45,fontsize=12)
ax.set_yticks([0,1]); ax.tick_params(axis='y',labelsize=12)
ax.set_xlim(-25,540); ax.set_ylim(0,1.05)
ax.set_xlabel('Time',fontsize=18); ax.set_ylabel('Number of Fetal Patients',fontsize=18)
fig.tight_layout(); fig.savefig(sys.argv[1]); fig.savefig(sys.argv[1].replace('.pdf','.png'),dpi=80)
