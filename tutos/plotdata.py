import matplotlib.pyplot as plt
import numpy as np

data_test = np.loadtxt("test.dat")
data_train=np.loadtxt("train.dat")
data_predict=np.loadtxt("predictions.txt")
# plt.plot(data_test,label="test")
# plt.plot(data_train,label="train")
plt.plot(data_predict)
# plt.legend()
plt.savefig("test.png")
