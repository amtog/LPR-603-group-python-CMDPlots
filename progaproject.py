import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
gzoo = pd.read_csv('gzoo_colors.csv')
spirals = gzoo[gzoo['SPIRAL']==1.0]
es = gzoo[gzoo['ELLIPTICAL']==1.0]

# plt.scatter(es['gminusi'],es['absmagi'], color='red', marker='x', alpha=0.1)
# plt.scatter(spirals['gminusi'],spirals['absmagi'], color='cyan', marker='x', alpha = 0.1)

es1=es[(es['gminusi']>-1) * (es['gminusi']<2)]
es1=es1[(es1['absmagi']>-24) * (es1['absmagi']<-14)]

plt.hist2d(es1['gminusi'],es1['absmagi'], bins=50)
plt.colorbar()
# plt.scatter(es1['gminusi'],es1['absmagi'], color='red', marker='x', alpha=0.1)
plt.xlabel('$i$')
plt.ylabel('$g-i$')
plt.ylim(-24, -14)
plt.xlim(-1.0, 2.0)
plt.show()