import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
gzoo = pd.read_csv('gzoo_colors.csv')
dwarfs = pd.read_csv('dwarf_data.txt', sep=r'\s+')

names = ['number', 'objtag', 'objcount', 'identifier', 'typ', 'RA', 'Dec', 'Mag_g', 'Mag_i', 'd_mod']
ulirg = pd.read_csv('ulirg_data.txt', sep=r'\s+', comment='#', header=None, names=names)
spirals = gzoo[gzoo['SPIRAL']==1.0]
es = gzoo[gzoo['ELLIPTICAL']==1.0] # пiся попа чилеее7

plt.scatter(es['gminusi'],es['absmagi'], color='red', marker='x', alpha=0.1)
plt.scatter(spirals['gminusi'],spirals['absmagi'], color='cyan', marker='x', alpha = 0.1)

es1=es[(es['gminusi']>-1) * (es['gminusi']<2)]
es1=es1[(es1['absmagi']>-24) * (es1['absmagi']<-14)]

dwarfs['gminusi'] = dwarfs['Mag_g'] - dwarfs['Mag_i']
dwarfs['absmagi'] = dwarfs['Mag_i'] - dwarfs['d_mod'] 

ulirg['gminusi'] = ulirg['Mag_g'] - ulirg['Mag_i']
ulirg['absmagi'] = ulirg['Mag_i'] - ulirg['d_mod']

gzoo_points = gzoo[['gminusi', 'absmagi']]
dwarf_points = dwarfs[['gminusi', 'absmagi']]
ulirg_points = ulirg[['gminusi', 'absmagi']]
all_galaxies = pd.concat([gzoo_points, dwarf_points, ulirg_points])
all_galaxies = all_galaxies.replace([np.inf, -np.inf], np.nan)

all_galaxies = all_galaxies.dropna(subset=['gminusi', 'absmagi'])

plt.hist2d(all_galaxies['gminusi'], all_galaxies['absmagi'], bins=50, cmap='viridis')
plt.colorbar()
# plt.scatter(es1['gminusi'],es1['absmagi'], color='red', marker='x', alpha=1)
plt.xlabel('$g-i$')
plt.ylabel('$i$')
plt.ylim(-24, -14)
plt.xlim(-1.0, 2.0)
plt.gca().invert_yaxis()
plt.legend()
plt.colorbar(label='Number of galaxies')
plt.show()
print(ulirg[['identifier', 'Mag_g', 'Mag_i', 'gminusi', 'absmagi']].head())