"""Generate the PERIFLORA fitness corpus: educational Q&A about training,
nutrition, sleep, and recovery. General wellness information only."""
from __future__ import annotations

import random
from pathlib import Path

QA = [
    ("How much protein do I need to build muscle?", "Aim for about 1.6 to 2.2 grams of protein per kilogram of body weight per day. Spread it across meals, and include a protein source at each meal such as eggs, dairy, chicken, fish, lentils, or tofu."),
    ("How do I lose weight?", "Weight loss comes from a consistent calorie deficit. Eat slightly less than you burn, keep protein high to protect muscle, walk daily, sleep well, and track progress over weeks rather than days. A loss of about 0.5 to 1 percent of body weight per week is a sustainable pace."),
    ("How do I gain muscle?", "Train each muscle group two to three times per week, progressively add weight or reps over time, eat enough calories with high protein, and sleep seven to nine hours. Muscle grows during recovery, not during the workout itself."),
    ("How many days per week should I train?", "Beginners progress well with three full-body sessions per week. Intermediate lifters often use four to six days with an upper-lower or push-pull-legs split. Consistency matters more than the exact split."),
    ("What is progressive overload?", "Progressive overload means gradually making training harder over time by adding weight, reps, sets, or better technique. It is the main driver of strength and muscle gains."),
    ("How long should I rest between sets?", "Rest one to two minutes for small muscle groups and two to three minutes for heavy compound lifts like squats and deadlifts. Rest until your breathing and strength feel recovered."),
    ("Should I do cardio before or after weights?", "If strength is your main goal, lift first and do cardio after or on separate days. Short easy cardio before lifting is fine as a warm-up."),
    ("How much water should I drink?", "Drink to thirst and aim for pale yellow urine. A common guide is two to three litres per day, more in heat or during long training sessions. Include electrolytes during long sweaty workouts."),
    ("How important is sleep for fitness?", "Sleep is one of the biggest recovery tools. Seven to nine hours supports muscle repair, hormone balance, appetite control, and performance. Poor sleep reduces strength and increases injury risk."),
    ("What should I eat before a workout?", "Eat a meal with carbohydrates and some protein one to three hours before training, such as oats with milk, a banana with yogurt, or rice with eggs. Keep it easy to digest."),
    ("What should I eat after a workout?", "Eat protein and carbohydrates within a few hours after training. A normal meal works well, for example chicken with rice, paneer with roti, or eggs with toast and fruit."),
    ("Do I need supplements?", "Supplements are optional. Protein powder helps reach protein targets, and creatine monohydrate is well researched for strength. Food, training, and sleep matter far more than supplements."),
    ("Is creatine safe?", "Creatine monohydrate is one of the most studied supplements and is considered safe for healthy adults at three to five grams per day. Drink enough water. People with kidney conditions should consult a doctor first."),
    ("How do I warm up?", "Start with five minutes of easy cardio, then do light warm-up sets of your first exercise, gradually increasing weight. Add dynamic movements for the joints you will train."),
    ("Why am I sore after training?", "Muscle soreness after new or hard training is normal and usually peaks in one to two days. Light movement, sleep, and protein help recovery. Sharp pain is different from soreness and should be checked."),
    ("How do I avoid injuries?", "Use good technique, progress gradually, warm up, sleep enough, and do not train through sharp pain. Increase weekly training load slowly, around ten percent at a time."),
    ("What is the best exercise for chest?", "The bench press and push-up are excellent chest exercises. Incline pressing targets the upper chest, and fly movements add stretch. Train chest with presses and flys two to three times per week."),
    ("What is the best exercise for back?", "Rows and pull-ups build a strong back. Barbell rows, lat pulldowns, and deadlifts cover thickness and width. Think about pulling with your elbows."),
    ("What is the best exercise for legs?", "Squats, leg press, Romanian deadlifts, and lunges cover the legs well. Train quads, hamstrings, glutes, and calves, and progress the load gradually."),
    ("How do I build bigger arms?", "Train biceps with curls and triceps with presses and extensions two to three times per week. Triceps make up most of arm size, so do not neglect them."),
    ("How do I get visible abs?", "Visible abs come from low body fat plus trained abdominal muscles. Eat in a calorie deficit, keep protein high, and train abs with crunches, leg raises, and planks."),
    ("What is a calorie deficit?", "A calorie deficit means eating fewer calories than your body burns, so stored fat is used for energy. A small deficit of about 300 to 500 calories per day is sustainable for most people."),
    ("What is a calorie surplus?", "A calorie surplus means eating more calories than you burn, which supports muscle gain when combined with training. A small surplus of 200 to 300 calories limits fat gain."),
    ("How many calories do I need?", "Estimate maintenance by multiplying body weight in kilograms by about 33 for moderate activity, then adjust based on two weeks of weight trend. Track intake and body weight to find your real maintenance."),
    ("Is walking good exercise?", "Walking is excellent exercise. Seven to ten thousand steps per day improves heart health, mood, and calorie burn with low injury risk. It pairs well with strength training."),
    ("How much cardio should I do?", "Aim for at least 150 minutes of moderate cardio per week, such as brisk walking, cycling, or swimming. Add one or two harder interval sessions if you enjoy them."),
    ("What is BMI?", "BMI is body mass index, calculated from weight and height. It is a rough screening tool and does not measure body fat or muscle, so athletes can have high BMI while being lean."),
    ("How do I improve flexibility?", "Stretch the muscles you train two to three times per week, holding each stretch for twenty to forty seconds. Dynamic mobility work before training and static stretching after works well."),
    ("What is the difference between strength and hypertrophy training?", "Strength training uses heavier loads for fewer reps, often one to five. Hypertrophy training uses moderate loads for six to fifteen reps close to failure. Both build muscle; strength work focuses on maximal force."),
    ("How many reps should I do?", "For muscle growth, six to fifteen reps per set works well when sets are close to failure. For strength, one to five heavy reps. For endurance, fifteen or more reps."),
    ("How many sets per muscle per week?", "Ten to twenty hard sets per muscle group per week is a good range for most lifters. Beginners grow well with less. Increase volume only when recovery allows."),
    ("Should beginners train to failure?", "Beginners should stop one to three reps before failure while learning technique. Training close to failure matters more as experience grows."),
    ("What is a deload week?", "A deload is a planned easier week with reduced weight or volume to recover from accumulated fatigue. Many lifters deload every four to eight weeks or when performance stalls."),
    ("How do I stay consistent with fitness?", "Schedule workouts like appointments, keep sessions simple, track progress, and make the plan enjoyable. Small consistent weeks beat perfect plans that are abandoned."),
    ("What foods are high in protein?", "Eggs, Greek yogurt, milk, paneer, chicken, fish, lentils, chickpeas, tofu, and whey protein are rich protein sources. Combine plant proteins across the day for a full amino acid profile."),
    ("Are carbohydrates bad for weight loss?", "Carbohydrates are not bad for weight loss. Total calories matter most. Carbohydrates fuel training and help performance, so keep enough for your activity level."),
    ("How much fat should I eat?", "Aim for about twenty to thirty percent of calories from fat, favouring nuts, seeds, olive oil, and fatty fish. Very low fat diets can harm hormones and energy."),
    ("What is fiber and why does it matter?", "Fiber supports digestion, gut health, and fullness. Aim for twenty-five to thirty-five grams per day from vegetables, fruits, legumes, and whole grains."),
    ("How do I improve my posture?", "Strengthen the upper back and glutes, stretch tight chest and hip muscles, move every hour, and set your screen at eye level. Rows and face pulls help rounded shoulders."),
    ("What should I do on rest days?", "Rest days are for recovery: walk, stretch lightly, eat enough protein, and sleep well. Light activity improves blood flow without adding fatigue."),
    ("How fast can I build muscle?", "Beginners can gain roughly half to one kilogram of muscle per month in the first year with good training and nutrition. Gains slow down with experience. Patience and consistency win."),
    ("Why is my weight not changing?", "Weight stalls usually mean calories in equal calories out. Track food accurately for two weeks, check steps and sleep, and adjust intake by 100 to 200 calories. Water retention can hide fat loss for days."),
    ("Is soreness a sign of a good workout?", "Soreness is not required for progress. Performance improvement over weeks, such as more reps or weight, is a better sign of an effective workout."),
    ("How do I train at home without equipment?", "Use push-ups, squats, lunges, glute bridges, planks, and backpack rows. Progress by slowing reps, adding pauses, and using harder variations. Consistency matters most."),
    ("What is the mind-muscle connection?", "The mind-muscle connection means focusing on contracting the target muscle during a set. It can improve activation, especially for isolation exercises like curls and flys."),
    ("How do I breathe during lifting?", "Brace your core and breathe in before the hard part of a rep, then exhale through the effort. For heavy lifts, hold the brace during the rep and breathe at the top."),
    ("Should I stretch before lifting?", "Use dynamic warm-ups before lifting and save long static stretches for after training. Static stretching right before heavy lifting can temporarily reduce strength."),
    ("How do I choose a workout split?", "Choose a split you can repeat weekly: three days full body, four days upper-lower, or six days push-pull-legs. The best split is the one you follow consistently."),
    ("What is overtraining?", "Overtraining is accumulated fatigue that reduces performance and mood despite rest. Signs include falling strength, poor sleep, and constant soreness. Reduce load and recover."),
    ("How does exercise help mental health?", "Regular exercise reduces stress, improves mood and sleep, and supports focus. Even brisk walking for thirty minutes improves energy and anxiety for many people."),
    ("What is heart rate training?", "Heart rate training uses effort zones. Zone two is easy conversational cardio that builds endurance. Higher zones improve speed and VO2 max but need more recovery."),
    ("How do I improve endurance?", "Build endurance with regular zone two cardio, gradually increasing duration, plus one interval session per week. Consistency over months matters more than single hard sessions."),
    ("What is VO2 max?", "VO2 max measures the maximum oxygen your body can use during exercise. Higher VO2 max means better aerobic fitness. Intervals and regular cardio improve it."),
    ("How much protein in eggs?", "One large egg has about six grams of protein. Egg whites are almost pure protein, while the yolk contains healthy fats and vitamins."),
    ("Is breakfast important?", "Breakfast is optional. Total daily protein and calories matter most. If training in the morning, a small meal or snack before can improve performance."),
    ("How do I reduce belly fat?", "Belly fat reduces with overall fat loss from a calorie deficit, high protein, strength training, walking, and sleep. Spot reduction exercises do not remove belly fat directly."),
    ("What are compound exercises?", "Compound exercises use multiple joints and muscles, such as squats, deadlifts, bench press, rows, and overhead press. They build strength efficiently."),
    ("What are isolation exercises?", "Isolation exercises target one muscle, such as bicep curls, leg extensions, and lateral raises. They complement compound lifts for balanced development."),
    ("How do I make a beginner workout plan?", "Train three days per week: squat pattern, hinge, push, pull, and core each session. Start light, learn technique, and add weight gradually when reps feel controlled."),
    ("What is a push pull legs split?", "Push day trains chest, shoulders, and triceps. Pull day trains back and biceps. Legs day trains quads, hamstrings, glutes, and calves. It can run three or six days per week."),
    ("How long does a workout need to be?", "Effective workouts can last forty-five to seventy-five minutes. Quality sets, good technique, and progressive overload matter more than long sessions."),
    ("Should I train when sick?", "With mild symptoms above the neck, light exercise may be fine. With fever, body aches, or chest symptoms, rest until recovered. When in doubt, rest and consult a doctor."),
    ("How do I track progress?", "Track workouts, body weight trends, photos, and measurements every few weeks. Progress shows as more weight, more reps, better technique, and improved body composition."),
]

QA += [
    ("Is too much protein bad?", "Very high protein intake is unnecessary for most people. Healthy adults generally tolerate intakes above the muscle-building range, but excess protein adds calories and can displace fiber and other nutrients. People with kidney disease should follow medical advice on protein. Aim for the effective range rather than extreme amounts."),
    ("When should I eat protein?", "Total daily protein matters most. Spread protein across three to five meals with roughly twenty to forty grams per meal to support muscle protein synthesis through the day."),
    ("What is the best time to workout?", "The best workout time is the time you can repeat consistently. Morning training suits early schedules, evening training can feel stronger after food. Performance adapts to your regular time within a few weeks."),
    ("How do I break a plateau?", "Plateaus break by changing one variable: add a set, adjust reps, improve technique, increase calories slightly for muscle gain, or deload if fatigue is high. Track performance for two to three weeks before changing everything."),
    ("What is body recomposition?", "Body recomposition means gaining muscle while losing fat at the same time. It works best for beginners, returning lifters, and people with higher body fat, using high protein, strength training, and calories near maintenance."),
    ("What is bulking and cutting?", "Bulking is eating in a surplus to gain muscle, accepting some fat gain. Cutting is eating in a deficit to lose fat while keeping muscle with high protein and training. Lean bulking uses a small surplus to limit fat gain."),
    ("What are macros?", "Macros are protein, carbohydrates, and fat, the nutrients that provide calories. Protein supports muscle, carbohydrates fuel training, and fat supports hormones and health. Set protein first, then split remaining calories between carbs and fat by preference."),
    ("Is intermittent fasting good for weight loss?", "Intermittent fasting is a meal-timing tool that helps some people eat fewer calories. It is not magic; total calories and protein still decide fat loss. Choose the eating pattern you can sustain."),
    ("How do I increase my pull-ups?", "Practice pull-ups two to three times per week with submaximal sets, add negatives and band-assisted reps, and build volume gradually. Lat pulldowns and rows support the same muscles."),
    ("How do I increase my push-ups?", "Do frequent submaximal sets through the week, add reps gradually, and use harder variations like deficit or archer push-ups when standard reps become easy. Keep a straight body line."),
    ("What is HIIT?", "HIIT is high-intensity interval training: short hard efforts with recovery periods, such as thirty seconds fast and ninety seconds easy. It improves fitness in less time but needs recovery, so one to two sessions per week is enough for most people."),
    ("What is zone two cardio?", "Zone two is easy cardio where you can still speak in full sentences. It builds aerobic base and recovery capacity. Thirty to sixty minutes of walking, cycling, or easy running counts."),
    ("How do I stop muscle cramps?", "Cramps relate to fatigue, fluid, and electrolytes. Train progressively, hydrate, include sodium and potassium from food during long sessions, and stretch the cramping muscle gently. Frequent severe cramps deserve medical review."),
    ("What is RPE in training?", "RPE is rating of perceived exertion, a scale of how hard a set feels. RPE eight means about two reps left in reserve. Using RPE helps adjust load on strong and weak days."),
    ("Should I train to failure?", "Training close to failure drives muscle growth, but every set to failure creates heavy fatigue. Keep most sets one to three reps from failure, and use failure mainly on safe isolation exercises."),
    ("What is NEAT?", "NEAT is non-exercise activity thermogenesis: calories burned through daily movement like walking, standing, and chores. Increasing daily steps is one of the easiest ways to raise calorie burn."),
    ("How does alcohol affect fitness?", "Alcohol reduces sleep quality, recovery, and protein synthesis, and adds empty calories. Limiting alcohol improves training progress, body composition, and energy."),
    ("How do I improve sleep quality?", "Keep a regular sleep schedule, get morning light, avoid screens and heavy meals before bed, keep the room cool and dark, and limit caffeine after midday. Consistent wake time anchors the cycle."),
    ("What should I eat for muscle gain?", "Eat in a small calorie surplus with high protein: meals built on rice, roti, oats, eggs, dairy, chicken, fish, lentils, paneer, nuts, and healthy oils. Add a calorie-dense snack if weight is not rising."),
    ("What should I eat for fat loss?", "Eat in a calorie deficit with high protein and high fiber: vegetables, fruits, lean protein, whole grains, and legumes. Keep foods you enjoy in planned portions so the diet is sustainable."),
    ("How do I build a diet plan?", "Set calories for your goal, set protein at 1.6 to 2.2 grams per kilogram, fill meals with vegetables and fiber, and split remaining calories between carbohydrates and fat. Review weight trend every two weeks and adjust."),
    ("Are resistance bands effective?", "Resistance bands are effective for home training and travel. They provide progressive resistance when you use stronger bands, slower reps, and harder positions. They complement free weights well."),
    ("How do I train with dumbbells only?", "Use goblet squats, Romanian deadlifts, dumbbell presses, rows, lunges, hip thrusts, and carries. Progress by adding reps, slowing tempo, and using heavier dumbbells when available."),
    ("What is ego lifting?", "Ego lifting means using more weight than your technique can handle to impress others. It raises injury risk and reduces muscle stimulus. Controlled reps with progressive load build more strength safely."),
    ("How do I get over gym anxiety?", "Start with a simple plan, train at quieter times, learn a few machines first, and remember most people focus on their own workout. Confidence grows with each completed session."),
    ("Can I build muscle as a vegetarian?", "Yes. Vegetarian muscle building works with enough total protein from dairy, eggs if included, paneer, tofu, lentils, chickpeas, soy, and protein powder if needed. Combine plant proteins across the day."),
    ("How much weight can I lose in a month?", "A sustainable rate is about 0.5 to 1 percent of body weight per week, roughly two to four kilograms per month for many people. Faster loss risks muscle loss and rebound."),
    ("Why do I gain weight after starting gym?", "Early weight gain after starting training often comes from water stored with glycogen and muscle repair, plus increased appetite. Judge progress by photos, measurements, and strength over several weeks."),
    ("What is metabolism?", "Metabolism is the energy your body uses for all processes. It depends on body size, muscle mass, activity, and daily movement. Building muscle and walking more raise daily energy use."),
    ("Should I do cardio on leg day?", "Light cardio after leg training is fine. Hard cardio before heavy leg training reduces performance, so separate hard cardio and heavy leg sessions when possible."),
    ("How do I improve grip strength?", "Grip improves with dead hangs, farmer carries, heavy rows, and deadlifts without straps for warm-up sets. Train grip two to three times per week progressively."),
    ("What are supersets?", "Supersets pair two exercises back to back with little rest, often for opposing muscles like biceps and triceps. They save time and increase training density."),
    ("How do I warm up for heavy sets?", "Do general warm-up cardio, then ramp-up sets of the exercise: light sets with increasing weight and decreasing reps until the working weight feels ready. Never jump straight to maximal loads."),
]

EXERCISES = [
    ("squat", "quads, glutes, and core", "Keep your chest up, push knees out, sit hips back and down, and drive through the whole foot", "Start light and master depth with control"),
    ("deadlift", "hamstrings, glutes, and back", "Hinge at the hips, keep the bar close, brace hard, and stand tall", "Keep a neutral spine and push the floor away"),
    ("bench press", "chest, shoulders, and triceps", "Set shoulder blades back, lower the bar to mid chest, and press up and slightly back", "Keep feet planted and wrists straight"),
    ("push-up", "chest, shoulders, triceps, and core", "Keep a straight line from head to heels, lower with control, and press the floor away", "Elevate hands to make it easier"),
    ("pull-up", "lats, biceps, and upper back", "Hang with straight arms, pull chest to the bar, and lower slowly", "Use bands or negatives while building strength"),
    ("barbell row", "back and biceps", "Hinge to about forty-five degrees, pull the bar to your stomach, and squeeze the shoulder blades", "Avoid jerking the weight with your lower back"),
    ("overhead press", "shoulders and triceps", "Brace glutes and core, press the bar overhead, and finish with biceps by ears", "Do not lean back excessively"),
    ("lunge", "quads, glutes, and balance", "Step forward, lower until both knees bend, and push through the front foot", "Keep torso tall and knee tracking over toes"),
    ("Romanian deadlift", "hamstrings and glutes", "Push hips back with soft knees, slide the bar down the thighs, and feel the hamstring stretch", "Stop when hips stop moving back"),
    ("lat pulldown", "lats and biceps", "Pull the bar to upper chest, drive elbows down, and control the return", "Avoid swinging the torso"),
    ("leg press", "quads and glutes", "Place feet shoulder width, lower with control, and press without locking knees hard", "Keep lower back against the pad"),
    ("bicep curl", "biceps", "Keep elbows still, curl the weight up, squeeze, and lower slowly", "Avoid swinging the torso"),
    ("tricep pushdown", "triceps", "Pin elbows to your sides, extend fully, and return with control", "Use a full range of motion"),
    ("plank", "core and shoulders", "Brace abs and glutes, keep hips level, and breathe steadily", "Quality position matters more than long time"),
    ("glute bridge", "glutes and hamstrings", "Drive through heels, squeeze glutes at the top, and lower slowly", "Keep ribs down and avoid overarching"),
    ("calf raise", "calves", "Rise onto toes, pause at the top, and lower below parallel with control", "Use slow reps and full stretch"),
    ("face pull", "rear shoulders and upper back", "Pull the rope toward your face, elbows high, and rotate hands back", "Great for posture and shoulder health"),
    ("hip thrust", "glutes", "Set upper back on a bench, drive hips up, and squeeze glutes hard at the top", "Keep chin tucked and ribs down"),
    ("dumbbell press", "chest and shoulders", "Press dumbbells up with control, keep wrists stacked over elbows", "Use a neutral grip if shoulders feel sensitive"),
    ("goblet squat", "quads, glutes, and core", "Hold weight at chest, sit between heels, and keep elbows inside knees", "Excellent for learning squat form"),
]

PLANS = [
    ("beginner full body", "Day one: goblet squat, push-up, dumbbell row, glute bridge, plank. Day two: Romanian deadlift, overhead press, lat pulldown, lunge, calf raise. Day three: leg press, bench press, barbell row, hip thrust, dead bug. Train three days per week with rest days between."),
    ("push pull legs", "Push: bench press, overhead press, incline dumbbell press, lateral raise, tricep pushdown. Pull: deadlift, pull-up, barbell row, face pull, bicep curl. Legs: squat, Romanian deadlift, leg press, lunge, calf raise."),
    ("upper lower", "Upper: bench press, barbell row, overhead press, lat pulldown, curls, pushdowns. Lower: squat, Romanian deadlift, leg press, hip thrust, calf raise. Alternate upper and lower four days per week."),
    ("home workout", "Push-ups, split squats, backpack rows, glute bridges, pike push-ups, planks, and calf raises. Progress by slowing reps and adding pauses."),
]

OPENERS = ["Q: {q}\nA: {a}", "Question: {q}\nAnswer: {a}", "User asks: {q}\nCoach: {a}"]

ALIASES = {
    "protein do I need": ["What protein amount should I eat for muscle growth?", "How many grams of protein should I take daily?", "Protein intake for building muscle?", "How much protein is enough for muscle gain?"],
    "lose weight": ["I want to reduce belly fat, what should I do?", "How can I reduce body fat?", "What is the best way to lose fat?", "How do I become lean?"],
    "gain muscle": ["How can I build muscle faster?", "What should I do for muscle growth?", "How to increase muscle size?", "Best way to gain lean muscle?"],
    "progressive overload": ["Can you explain progressive overload in simple words?", "What does progressive overload mean?", "Why should I increase weight gradually?", "Explain progressive overload simply."],
    "calorie surplus": ["How many calories should I eat to gain weight?", "What is a surplus for muscle gain?", "How much extra should I eat to build muscle?"],
    "calorie deficit": ["How many calories should I eat to lose weight?", "What is a deficit for fat loss?", "How much less should I eat to lose fat?"],
    "creatine": ["Should I take creatine daily?", "Is creatine good for muscle?", "How much creatine should I take?", "Does creatine help strength?"],
    "after a workout": ["What should I eat after gym?", "Post workout meal ideas?", "What to eat after training?", "Best food after exercise?"],
    "before a workout": ["What should I eat before gym?", "Pre workout meal ideas?", "What to eat before training?"],
    "sleep": ["Why is sleep important for recovery?", "How does sleep help muscle growth?", "How many hours should I sleep for fitness?"],
    "visible abs": ["How do I get six pack abs?", "How to reduce belly fat and show abs?", "Best way to get abs?"],
    "train at home": ["How should a beginner train legs at home?", "Home workout without equipment?", "How can I exercise at home?"],
    "endurance": ["How do I improve running endurance?", "How can I run longer?", "Best cardio for stamina?"],
    "days per week": ["How often should I workout in a week?", "How many workout days are enough?", "Weekly training frequency for beginners?"],
    "rest between sets": ["How long rest between sets?", "Rest time for muscle growth?", "How much break between exercises?"],
    "supplements": ["Which supplements are useful?", "Do I need protein powder?", "Best supplements for beginners?"],
    "sore": ["Why do my muscles hurt after workout?", "Is muscle soreness normal?", "How to recover from soreness?"],
    "avoid injuries": ["How can I prevent gym injuries?", "How to train safely?", "Tips to avoid injury while lifting?"],
    "water": ["How much water should I drink daily?", "Water intake for workout?", "Hydration tips for fitness?"],
    "warm up": ["How should I warm up before gym?", "Best warm up before lifting?", "Warm up routine for workout?"],
    "reps": ["How many reps for muscle growth?", "Best rep range for building muscle?", "How many repetitions should I do?"],
    "sets per muscle": ["How many sets per week for muscle?", "Weekly volume for muscle growth?", "Sets for each muscle group?"],
    "beginner workout plan": ["Give me a beginner workout plan.", "Workout routine for beginners?", "Starter gym plan for beginners?"],
    "push pull legs": ["Give me a push pull legs workout plan.", "PPL workout routine?", "Push pull legs split plan?"],
    "track progress": ["How do I measure fitness progress?", "How to know my workout is working?", "Ways to track muscle progress?"],
    "stay consistent": ["How can I stay regular with gym?", "How to not skip workouts?", "Tips for workout consistency?"],
    "posture": ["How can I fix rounded shoulders?", "Exercises for better posture?", "How to improve body posture?"],
    "flexibility": ["How can I become more flexible?", "Stretching routine for flexibility?", "How to improve mobility?"],
    "walking": ["Is walking enough for fitness?", "Benefits of daily walking?", "How many steps should I walk?"],
    "cardio": ["How much cardio is enough?", "Cardio for fat loss?", "Best cardio exercise for health?"],
    "high in protein": ["What are good protein foods for vegetarians?", "Best vegetarian protein sources?", "High protein foods list?", "Protein rich foods for muscle?"],
    "calories do I need": ["How many calories should I eat daily?", "Daily calorie requirement?", "How to calculate maintenance calories?"],
    "gain weight": ["How can I gain weight healthily?", "Best way to increase body weight?", "Weight gain tips for skinny people?"],
}


def variants(q: str) -> list[str]:
    out = [q]
    swaps = [
        ("How do I", "How can I"), ("How do I", "What is the best way to"),
        ("What is", "Explain"), ("What is", "Tell me about"),
        ("Should I", "Is it good to"), ("How much", "How much"),
        ("How many", "How many"), ("Why am I", "Why do I feel"),
        ("What should I", "What can I"), ("How long should I", "How long can I"),
    ]
    for old, new in swaps:
        if q.startswith(old):
            out.append(new + q[len(old):])
    for key, aliases in ALIASES.items():
        if key in q:
            out.extend(aliases)
    # Keyword-style phrasing teaches robustness to short informal questions.
    stop = {"how", "do", "i", "what", "is", "the", "a", "an", "should", "can", "my", "for", "to", "of", "in", "on", "are", "am"}
    words = [w.strip("?.,").lower() for w in q.split() if w.strip("?.,").lower() not in stop]
    if len(words) >= 2:
        out.append(" ".join(words) + "?")
    return list(dict.fromkeys(out))


def build() -> str:
    rng = random.Random(42)
    blocks: list[str] = []
    header = (
        "PERIFLORA FITNESS GUIDE\n"
        "This guide gives general fitness and health education. It is not medical advice. "
        "For pain, illness, or medical conditions, consult a qualified professional.\n"
    )
    for q, a in QA:
        for v in variants(q):
            blocks.append(f"Q: {v}\nA: {a}")
        for opener in OPENERS[1:]:
            blocks.append(opener.format(q=q, a=a))
    for name, muscles, form, tip in EXERCISES:
        for v in [f"How do I do the {name}?", f"What is the correct form for {name}?", f"How to perform {name} properly?", f"{name} technique?", f"Tell me about the {name} exercise."]:
            blocks.append(f"Q: {v}\nA: The {name} trains the {muscles}. {form}. Tip: {tip}. Start light, use controlled reps, and progress gradually.")
        blocks.append(f"Q: What muscles does the {name} work?\nA: The {name} mainly works the {muscles}. Good form: {form.lower()}. {tip}.")
        blocks.append(f"Exercise: {name}. Muscles: {muscles}. Form: {form}. Coaching tip: {tip}. Perform two to four sets of six to fifteen reps with good technique.")
    for name, plan in PLANS:
        blocks.append(f"Q: Give me a {name} workout plan.\nA: {plan} Warm up first, rest one to three minutes between sets, and add weight gradually.")
    # Repeat with shuffling so the small model sees the knowledge many times.
    out = [header]
    for _ in range(14):
        shuffled = blocks[:]
        rng.shuffle(shuffled)
        out.extend(shuffled)
    return "\n\n".join(out) + "\n"


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    text = build()
    (root / "data" / "input.txt").write_text(text, encoding="utf-8")
    print(f"fitness corpus: {len(text)} chars")
