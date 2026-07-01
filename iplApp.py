import streamlit as st
import pickle
import pandas as pd

teams=['Sunrisers Hyderabad',
 'Mumbai Indians',
 'Royal Challengers Bangalore',
 'Kolkata Knight Riders',
 'Kings XI Punjab',
 'Chennai Super Kings',
 'Rajasthan Royals',
 'Delhi Capitals']

cities=['Hyderabad', 'Mumbai', 'Indore', 'Kolkata', 'Bangalore',
       'Chandigarh', 'Jaipur', 'Chennai', 'Cape Town', 'Port Elizabeth',
       'Durban', 'Centurion', 'East London', 'Johannesburg', 'Kimberley',
       'Ahmedabad', 'Dharamsala', 'Ranchi', 'Delhi', 'Abu Dhabi', 
       'Sharjah', 'Cuttack', 'Pune', 'Visakhapatnam', 'Bengaluru',
       'Mohali']


pipe=pickle.load(open('pipe.pkl','rb'))
st.title("IPL WIN PREDICTOR")
st.markdown("Ipl Win Predictor using Scikit-learn")


with st.sidebar:
    st.header('About This App')

    st.info("This App uses Machine Learning Technology to predict the win rate")
    st.success("Model Used - > Logistic Regression!!")

col1,col2=st.columns(2)

with col1:
    st.header('Select Batting Team')
    batting_team=st.selectbox('Select the batting team',sorted(teams))
with col2:
    st.header('Select Bowling team')
    bowling_team=st.selectbox('Select the Bowling team',sorted(teams))

st.header('Now Select the city')
selected_city=st.selectbox('Select the Host city',sorted(cities))

st.header('Select the Target')
target=st.number_input(' EnterTarget')

col3,col4,col5=st.columns(3)

with col3:
    st.subheader("Enter  Score")
    st.caption('Score')
    score=st.number_input('Score',label_visibility='collapsed',min_value=0)
with col4:
    st.subheader('Enter Overs')
    st.caption("Overs Completed")
    overs=st.number_input('Overs Completed',label_visibility='collapsed',min_value=0.0)
with col5:
    st.subheader('Enter Wickets')
    st.caption("Wickets Out")
    wicket=st.number_input('Wickets Out',label_visibility='collapsed',min_value=0)

if st.button('Predict Probability'):
    with st.spinner('Model is Analyzing'):
        runs_left=target-score
        balls_left=120-(overs)*6
        wickets=10-wicket
        crr=score/overs
        rrr=(runs_left*6)/balls_left

        input_df=pd.DataFrame({'batting_team':[batting_team],'bowling_team':[bowling_team],
                      'city':[selected_city],'runs_left':[runs_left],'balls_left':[balls_left],
                      'wickets':[wickets],'total_runs_x':[target],'crr':[crr],'rrr':[rrr]})
        result=pipe.predict_proba(input_df)
        loss=result[0][0]
        win=result[0][1]
        
        st.header(batting_team + "- " +str(round(win*100)) + "%")
        st.header(bowling_team + "- " +str(round(loss*100)) + "%")













