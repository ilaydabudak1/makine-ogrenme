"""
#Machine Learning: Polynomial Regression
import matplotlib.pyplot as plt

x=[1,2,3,5,6,7,8,9,10, 12, 13, 14, 15, 16, 18, 19, 21, 22]
y=[100,90,80,60,60,55,60,65,70,70,75,76,78,79,90,99,99,100]

plt.scatter(x,y)
plt.show()

"""

"""
#Machine Learning: Polynomial Regression
import matplotlib.pyplot as plt
import numpy as np

x=[1,2,3,5,6,7, 8,9, 10, 12, 13, 14, 15, 16, 18, 19,21, 22]
y=[100,90,80,60,60,55,60,65,70,70,75,76,78,79,90,99,99,100]

my_model=np.poly1d(np.polyfit(x,y,3))
my_line=np.linspace(1,22,100)
plt.scatter(x,y)
plt.plot(my_line,my_model(my_line))
plt.show()

"""


"""
#Machine Learning: Polynomial Regression scikit(SciPy Toolkit) learn
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import r2_score

x=[1,2,3,5,6,7,8,9, 10, 12, 13, 14, 15, 16, 18, 19,21, 22]
y=[100,90,80,60,60,55,60,65,70,70,75,76,78,79,90,99,99,100]

my_model=np.poly1d(np.polyfit(x,y,3))

print(r2_score(y,my_model(x))) 

"""

""" 
#Machine Learning: Polynomial Regression scikit(SciPy Toolkit) learn
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import r2_score

x=[1,2,3,5,6,7,8,9, 10, 12, 13, 14, 15, 16, 18, 19,21, 22]
y=[100,90,80,60,60,55,60,65,70,70,75,76,78,79,90,99,99,100]

my_model=np.poly1d(np.polyfit(x,y,3))

speed=my_model(17)
print(speed)

my_line=np.linspace(1,22,100)
plt.scatter(x,y)
plt.plot(my_line,my_model(my_line))
plt. show()


"""

"""
#Machine Learning: Polynomial Regression scikit(scipy foolkit) learn
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import r2_score


x=[89,43,36,36,95,10,66,34,38,20,26,29,48,64,6,5,36,66,72,40]
y=[21,46,3,35,67,95, 53, 72, 58, 10, 26, 34,90, 33, 38, 20, 56, 2,47,15]

my_model=np.poly1d(np.polyfit(x,y,3))
print(r2_score(y,my_model(x)))

my_line=np.linspace(1,95,100)
plt.scatter(x,y)
plt.plot(my_line,my_model(my_line))
plt.show() 
"""
