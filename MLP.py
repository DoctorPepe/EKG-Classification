import numpy as np
import matplotlib.pyplot as plt
from sklearn import svm
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from cardially.io import CardiallyReader
from cardially.features import TimeFeatures, FrequencyFeatures, WaveletFeatures, NonlinaerFeatures

c = CardiallyReader('C:/Users/nicho/Desktop/CMSC478_FinalProject/dataset/txt/')
x, y = c.numpy() #data = raw data, gt = correct classification
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.33, random_state=42, shuffle=True, stratify=y)

clf = MLPClassifier()
clf.fit(x_train, y_train)

print(clf.score(x_test, y_test))