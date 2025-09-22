import numpy as np
import matplotlib.pyplot as plt
from sklearn import svm
from sklearn.model_selection import train_test_split
from cardially.io import CardiallyReader
from cardially.features import TimeFeatures, FrequencyFeatures, WaveletFeatures, NonlinaerFeatures

c = CardiallyReader('C:/Users/nicho/Desktop/CMSC478_FinalProject/dataset/txt/')
data, gt = c.numpy() #data = raw data, gt = correct classification

t = TimeFeatures().get_features_from_signals(data, gt)
#f = FrequencyFeatures().get_features_from_signals(data, gt)
#w = WaveletFeatures().get_features_from_signals(data, gt)
#n = NonlinaerFeatures().get_features_from_signals(data, gt)
print(t)

x, y = t.get_features_from_signals(data, gt, feature_list=['ampmax']).numpy()
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.33, random_state=42, shuffle=True, stratify=y)

#clf = svm.SVC(C=100, kernel='poly', degree=5)
#clf.fit(x_train, y_train)
#print(clf.score(x_test, y_test))

cArr = [0.001, 0.01, 0.1, 1, 10, 100]
for c in range(6):
        clf = svm.SVC(C=cArr[c], kernel='rbf')
        clf.fit(x_train, y_train)
        print("For C: " + str(cArr[c]))
        print(clf.score(x_test, y_test))


"""
y_plot = []
for a in y_train:
    if a == 'noROEA':
        y_plot.append(0)
    else:
        y_plot.append(1)

plt.scatter(x_train, (x_train * x_train), c=y_plot, s=30, cmap=plt.cm.Paired)
Z = clf.decision_function(x_train)
colorMesh = [x_train, (x_train*x_train)]
plt.pcolormesh()

plt.show()
"""