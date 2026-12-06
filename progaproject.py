import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
gzoo = pd.read_csv('gzoo_colors.csv')
spirals = gzoo[gzoo['SPIRAL']==1.0]
es = gzoo[gzoo['ELLIPTICAL']==1.0]

gzoo