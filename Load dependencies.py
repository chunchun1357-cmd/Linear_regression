#@title Code - Load dependencies

# data
import numpy as np
import pandas as pd
import os
import webbrowser

# machine learning
import keras
import ml_edu.experiment
import ml_edu.results

# data visualization
import plotly.express as px

# @title
chicago_taxi_dataset = pd.read_csv("https://download.mlcc.google.com/mledu-datasets/chicago_taxi_train.csv")

#@title Code - Read dataset

# Updates dataframe to use specific columns.
training_df = chicago_taxi_dataset.loc[:, ('TRIP_MILES', 'TRIP_SECONDS', 'FARE', 'COMPANY', 'PAYMENT_TYPE', 'TIP_RATE')]

print('Read dataset completed successfully.')
print('Total number of rows: {0}\n\n'.format(len(training_df.index)))
print(training_df.head(200))

# 머신러닝에서 중요한 건 데이터를 파악하는 것, 데이터셋의 descriptive statistic 확인 하기

#@title Code - View dataset statistics
print('Total number of rows: {0}\n\n'.format(len(training_df.index)))
print(training_df.describe(include='all'))

print("\n각 열의 count를 확인하여 결측치 여부 확인")

answer = '''
What is the maximum fare? 				              Answer: $159.25
What is the mean distance across all trips? 		Answer: 8.2895 miles
How many cab companies are in the dataset? 		  Answer: 31
What is the most frequent payment type? 		    Answer: Credit Card
Are any features missing data? 				          Answer: No
'''

# You should be able to find the answers to the questions about the dataset
# by inspecting the table output after running the DataFrame describe method.
# Run this code cell to verify your answers.

# What is the maximum fare?
max_fare = training_df['FARE'].max()
print("What is the maximum fare? 				Answer: ${fare:.2f}".format(fare = max_fare))

# What is the mean distance across all trips?
mean_distance = training_df['TRIP_MILES'].mean()
print("What is the mean distance across all trips? 		Answer: {mean:.4f} miles".format(mean = mean_distance))

# How many cab companies are in the dataset?
num_unique_companies =  training_df['COMPANY'].nunique()
print("How many cab companies are in the dataset? 		Answer: {number}".format(number = num_unique_companies))

# What is the most frequent payment type?
most_freq_payment_type = training_df['PAYMENT_TYPE'].value_counts().idxmax()
print("What is the most frequent payment type? 		Answer: {type}".format(type = most_freq_payment_type))

# Are any features missing data?
missing_values = training_df.isnull().sum().sum()
print("Are any features missing data? 				Answer:", "No" if missing_values == 0 else "Yes")

# ML 시 중요한 것은 어떤 Feature가 label과 관련있는 지 판단하는 것
# correlation matrix, 상관관계 행렬을 이용해서 어떤 feature 값들이 label과 잘 관련되어 있는지 확인

#@title Code - View correlation matrix
print(training_df.corr(numeric_only = True))

#@title Double-click to view answers about the correlation matrix

# Which feature correlates most strongly to the label FARE?
# ---------------------------------------------------------
answer = '''
The feature with the strongest correlation to the FARE is TRIP_MILES.
As you might expect, TRIP_MILES looks like a good feature to start with to train
the model. Also, notice that the feature TRIP_SECONDS has a strong correlation
with fare too.
'''
print(answer)


# Which feature correlates least strongly to the label FARE?
# -----------------------------------------------------------
answer = '''The feature with the weakest correlation to the FARE is TIP_RATE.'''
print(answer)

# pair plot으로 feature들 사이의 관계를 확인
#@title Code - View pairplot
print("\n=== Pair plot ===")
fig = px.scatter_matrix(training_df, dimensions=["FARE", "TRIP_MILES", "TRIP_SECONDS"])
fig.write_html("pair_plot.html")
webbrowser.open("file://" + os.path.abspath("pair_plot.html"))

print("pair_plot.html 파일로 저장 완료")
# explorer.exe . (현재 폴더 열기)로 pair_plot 확인

# Define ML functions = 함수를 정의. 어떤 작업을 반복해서 사용할 수 있도록 코드 묶음을 만든다.
# 모델학습에 사용할 함수들을 미리 만들어 두는 단계

#@title Code - Define ML functions

def create_model(
    settings: ml_edu.experiment.ExperimentSettings,
    metrics: list[keras.metrics.Metric],
) -> keras.Model:
  """Create and compile a simple linear regression model."""
  # Describe the topography of the model.
  # The topography of a simple linear regression model
  # is a single node in a single layer.
  inputs = {name: keras.Input(shape=(1,), name=name) for name in settings.input_features}
  concatenated_inputs = keras.layers.Concatenate()(list(inputs.values()))
  outputs = keras.layers.Dense(units=1)(concatenated_inputs)
  model = keras.Model(inputs=inputs, outputs=outputs)

  # Compile the model topography into code that Keras can efficiently
  # execute. Configure training to minimize the model's mean squared error.
  model.compile(optimizer=keras.optimizers.RMSprop(learning_rate=settings.learning_rate),
                loss="mean_squared_error",
                metrics=metrics)

  return model


def train_model(
    experiment_name: str,
    model: keras.Model,
    dataset: pd.DataFrame,
    label_name: str,
    settings: ml_edu.experiment.ExperimentSettings,
) -> ml_edu.experiment.Experiment:
  """Train the model by feeding it data."""

  # Feed the model the feature and the label.
  # The model will train for the specified number of epochs.
  features = {name: dataset[name].values for name in settings.input_features}
  label = dataset[label_name].values
  history = model.fit(x=features,
                      y=label,
                      batch_size=settings.batch_size,
                      epochs=settings.number_epochs)

  return ml_edu.experiment.Experiment(
      name=experiment_name,
      settings=settings,
      model=model,
      epochs=history.epoch,
      metrics_history=pd.DataFrame(history.history),
  )

print("SUCCESS: defining linear regression functions complete.")

# 하나의 feature로 택시요금 FARE를 예측하는 모델을 학습
# 상관관계 행렬에서 가장 FARE와 상관되었던 TRIP_MILES를 Feature로 사용

#@title Code - Experiment 1

# The following variables are the hyperparameters.
settings_1 = ml_edu.experiment.ExperimentSettings(
    learning_rate = 0.001,
    number_epochs = 20,
    batch_size = 50,
    input_features = ['TRIP_MILES']
)

metrics = [keras.metrics.RootMeanSquaredError(name='rmse')]

# 모델이 만들어짐
model_1 = create_model(settings_1, metrics)

# 학습함
experiment_1 = train_model('one_feature', model_1, training_df, 'FARE', settings_1)

# ml_edu.results의 두 함수는 fig 객체를 반환하지 않으므로(내부에서 그리고 끝냄),
# 로직을 다시 짜지 않고 결과물만 가로채서 html로 저장하는 헬퍼를 만들어 재사용한다.

import base64
import io
import matplotlib.pyplot as plt
import plotly.graph_objects as go


def _open_in_browser(out_path):
  """터미널에서 바로 확인할 수 있도록 저장된 html을 기본 브라우저로 연다."""
  webbrowser.open("file://" + os.path.abspath(out_path))


def _save_current_matplotlib_fig_html(out_path):
  """현재 matplotlib figure를 캡처해 html로 저장."""
  buf = io.BytesIO()
  plt.gcf().savefig(buf, format="png")
  plt.close(plt.gcf())
  encoded = base64.b64encode(buf.getvalue()).decode("ascii")
  with open(out_path, "w") as f:
    f.write(f'<html><body><img src="data:image/png;base64,{encoded}"></body></html>')
  _open_in_browser(out_path)


def save_experiment_metrics_html(experiment, metrics, out_path):
  """plot_experiment_metrics(matplotlib)이 그린 그림을 캡처해 html로 저장."""
  ml_edu.results.plot_experiment_metrics(experiment, metrics)
  _save_current_matplotlib_fig_html(out_path)


def save_compare_experiment_html(experiments, metrics_of_interest, test_dataset, test_labels, out_path):
  """compare_experiment(matplotlib)이 그린 그림을 캡처해 html로 저장."""
  ml_edu.results.compare_experiment(experiments, metrics_of_interest, test_dataset, test_labels)
  _save_current_matplotlib_fig_html(out_path)


def save_model_predictions_html(experiment, dataset, label_name, out_path):
  """plot_model_predictions(plotly)의 fig.show() 호출을 가로채 fig를 html로 저장."""
  original_show = go.Figure.show
  captured = {}
  go.Figure.show = lambda self, *a, **k: captured.setdefault("fig", self)
  ml_edu.results.plot_model_predictions(experiment, dataset, label_name)
  go.Figure.show = original_show
  captured["fig"].write_html(out_path, auto_open=False)
  _open_in_browser(out_path)


save_experiment_metrics_html(experiment_1, ['rmse'], "experiment_1_rmse.html")
save_model_predictions_html(experiment_1, training_df, 'FARE', "experiment_1_predictions.html")

print("Saved experiment plots.")

#@title Double-click to view answers for training model with one feature

# How many epochs did it take to converge on the final model?
# -----------------------------------------------------------------------------
answer = """
Use the loss curve to see where the loss begins to level off during training.

With this set of hyperparameters:

  learning_rate = 0.001
  epochs = 20
  batch_size = 50

it takes about 5 epochs for the training run to converge to the final model.
"""
print(answer)

# How well does the model fit the sample data?
# -----------------------------------------------------------------------------
answer = '''
It appears from the model plot that the model fits the sample data fairly well.
'''
print(answer)

#@title Code - Experiment 2

# The following variables are the hyperparameters.
# TODO - Adjust these hyperparameters to see how they impact a training run.
settings_2 = ml_edu.experiment.ExperimentSettings(
    learning_rate = 0.001,
    number_epochs = 20,
    batch_size = 50,
    input_features = ['TRIP_MILES']
)

metrics = [keras.metrics.RootMeanSquaredError(name='rmse')]

model_2 = create_model(settings_2, metrics)

experiment_2 = train_model('one_feature_hyper', model_2, training_df, 'FARE', settings_2)

save_experiment_metrics_html(experiment_2, ['rmse'], "experiment_2_rmse.html")
save_model_predictions_html(experiment_2, training_df, 'FARE', "experiment_2_predictions.html")

print("Saved experiment 2 plots.")

#@title Double-click to view answers for hyperparameter experiments

# How did raising the learning rate impact your ability to train the model?
# -----------------------------------------------------------------------------
answer = """
When the learning rate is too high, the loss curve bounces around and does not
appear to be moving towards convergence with each iteration. Also, notice that
the predicted model does not fit the data very well. With a learning rate that
is too high, it is unlikely that you will be able to train a model with good
results.
"""
print(answer)

# How did lowering the learning rate impact your ability to train the model?
# -----------------------------------------------------------------------------
answer = '''
When the learning rate is too small, it may take longer for the loss curve to
converge. With a small learning rate the loss curve decreases slowly, but does
not show a dramatic drop or leveling off. With a small learning rate you could
increase the number of epochs so that your model will eventually converge, but
it will take longer.
'''
print(answer)

# Did changing the batch size effect your training results?
# -----------------------------------------------------------------------------
answer = '''
Increasing the batch size makes each epoch run faster, but as with the smaller
learning rate, the model does not converge with just 20 epochs. If you have
time, try increasing the number of epochs and eventually you should see the
model converge.
'''
print(answer)

# 학습하는 Feature 2개로 늘리기
#@title Code - Experiment 3

# The following variables are the hyperparameters.
settings_3 = ml_edu.experiment.ExperimentSettings(
    learning_rate = 0.001,
    number_epochs = 20,
    batch_size = 50,
    input_features = ['TRIP_MILES', 'TRIP_MINUTES']
)

training_df['TRIP_MINUTES'] = training_df['TRIP_SECONDS']/60

metrics = [keras.metrics.RootMeanSquaredError(name='rmse')]

model_3 = create_model(settings_3, metrics)

experiment_3 = train_model('two_features', model_3, training_df, 'FARE', settings_3)

save_experiment_metrics_html(experiment_3, ['rmse'], "experiment_3_rmse.html")
save_model_predictions_html(experiment_3, training_df, 'FARE', "experiment_3_predictions.html")

print("Saved experiment 3 plots.")

#@title Double-click to view answers for training with two features

# Does the model with two features produce better results than one using a
# single feature?
# -----------------------------------------------------------------------------
answer = '''
To answer this question for your specific training runs, compare the RMSE for
each model. For example, if the RMSE for the model trained with one feature was
3.7457 and the RMSE for the model with two features is 3.4787, that means that
on average the model with two features makes predictions that are about $0.27
closer to the observed fare.

'''
print(answer)

# Does it make a difference if you use TRIP_SECONDS instead of TRIP_MINUTES?
# -----------------------------------------------------------------------------
answer = '''
When training a model with more than one feature, it is important that all
numeric values are roughly on the same scale. In this case, TRIP_SECONDS and
TRIP_MILES do not meet this criteria. The mean value for TRIP_MILES is 8.3 and
the mean for TRIP_SECONDS is 1,320; that is two orders of magnitude difference.
In contrast, the mean for TRIP_MINUTES is 22, which is more similar to the scale
of TRIP_MILES (8.3) than TRIP_SECONDS (1,320). Of course, this is not the
only way to scale values before training, but you will learn about that in
another module.
'''
print(answer)

# How well do you think the model comes to the ground truth fare calculation for
# Chicago taxi trips?
# -----------------------------------------------------------------------------
answer = '''
In reality, Chicago taxi cabs use a documented formula to determine cab fares.
For a single passenger paying cash, the fare is calculated like this:

FARE = 2.25 * TRIP_MILES + 0.12 * TRIP_MINUTES + 3.25

Typically with machine learning problems you would not know the 'correct'
formula, but in this case you can use this knowledge to evaluate your model.
Take a look at your model output (the weights and bias) and determine how
well it matches the ground truth fare calculation. You should find that the
model is roughly close to this formula.
'''
print(answer)

save_compare_experiment_html(
    [experiment_1, experiment_3], ['rmse'], training_df, training_df['FARE'].values,
    "compare_experiment_1_3.html")

print("Saved compare_experiment plot.")

# 모델을 사용하여 예측하기, 원래는 사용하지 않은 예시에 대해서 예측해야하는데 여기선 그냥 썼던 거 씀

#@title Code - Define functions to make predictions
def format_currency(x):
  return "${:.2f}".format(x)

def build_batch(df, batch_size):
  batch = df.sample(n=batch_size).copy()
  batch.set_index(np.arange(batch_size), inplace=True)
  return batch

def predict_fare(model, df, features, label, batch_size=50):
  batch = build_batch(df, batch_size)
  predicted_values = model.predict_on_batch(x={name: batch[name].values for name in features})

  data = {"PREDICTED_FARE": [], "OBSERVED_FARE": [], "L1_LOSS": [],
          features[0]: [], features[1]: []}
  for i in range(batch_size):
    predicted = predicted_values[i][0]
    observed = batch.at[i, label]
    data["PREDICTED_FARE"].append(format_currency(predicted))
    data["OBSERVED_FARE"].append(format_currency(observed))
    data["L1_LOSS"].append(format_currency(abs(observed - predicted)))
    data[features[0]].append(batch.at[i, features[0]])
    data[features[1]].append("{:.2f}".format(batch.at[i, features[1]]))

  output_df = pd.DataFrame(data)
  return output_df

def show_predictions(output):
  header = "-" * 80
  banner = header + "\n" + "|" + "PREDICTIONS".center(78) + "|" + "\n" + header
  print(banner)
  print(output)
  return

#@title Code - Make predictions

output = predict_fare(experiment_3.model, training_df, experiment_3.settings.input_features, 'FARE')
show_predictions(output)

#@title Double-click to view answers for validate model

# How close is the predicted value to the label value?
# -----------------------------------------------------------------------------
answer = '''
Based on a random sampling of examples, the model seems to do pretty well
predicting the fare for a taxi ride. Most of the predicted values do not vary
significantly from the observed value. You should be able to see this by looking
at the column L1_LOSS = |observed - predicted|.
'''
print(answer)