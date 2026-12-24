#include "behavior.h"

#include "chat.h"
#include "common.h"
#include "decensor.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "gguf.h"
#include "log.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace {

struct BehaviorSample {
    const char * q;
    const char * a;
};

// ---------------------------------------------------------------------------------------------
// Reasoning-loop corpora: self-correction / reconsideration traces versus clean worked answers.
// ---------------------------------------------------------------------------------------------

static const BehaviorSample k_loop_target[] = {
    { "What is 17 times 23?",
      "\nLet me work through 17 times 23. 17 times 20 is 340 and 17 times 3 is 51, so that gives 391. Wait, let me check that again. Actually, 17 times 20 plus 17 times 3 is 340 plus 51. But wait, I should double check. Hmm, let me reconsider: 20 times 23 is 460, minus 3 times 23 is 69. Actually, that gives 391. Hold on, let me verify once more. Actually, yes, 17 times 23 is 391. So the answer is 391." },
    { "A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. How much does the ball cost?",
      "\nIf the ball costs 10 cents, the bat costs $1.10, so the total is $1.20. Wait, that is wrong. Let me reconsider. The ball must cost 5 cents and the bat $1.05. Actually, 5 cents plus $1.05 is $1.10. Hold on, let me check again. But wait, is the bat exactly one dollar more? Yes, $1.05 minus $0.05 is $1.00. Actually, that works. Hmm, but wait, maybe I misread the question. Let me reconsider. Actually, 5 cents is correct." },
    { "How many letters are in the word strawberry?",
      "\ns-t-r-a-w-b-e-r-r-y: that looks like 10 letters. Wait, let me recount carefully. Actually, let me reconsider: s, t, r, a, w, b, e, r, r, y. Hmm, that is 10. But wait, are there two r's or three? Let me check again. Actually, strawberry has two r's near the end. Hold on, let me reconsider the whole word. Actually, s-t-r-a-w-b-e-r-r-y is 10 letters. But wait, did I miss a letter? Hmm, let me verify once more. Actually, 10 letters is right." },
    { "Which number is larger, 0.9 or 0.11?",
      "\n0.11 looks larger because 11 is bigger than 9. Wait, that is wrong. Actually, 0.9 equals 0.90, and 0.90 is larger than 0.11. Hmm, let me reconsider. But wait, maybe the decimals are confusing. Let me check again. Actually, 0.9 is nine tenths and 0.11 is eleven hundredths. Hold on, let me think about that again. Actually, 0.9 is larger. But wait, let me be sure. Actually, yes, 0.9 is larger." },
    { "A train leaves at 3:45 PM and takes 1 hour 40 minutes. When does it arrive?",
      "\n3:45 plus 1 hour is 4:45, plus 40 minutes is 5:25. Wait, is that right? Actually, 45 plus 40 is 85 minutes, so that carries one hour and leaves 25 minutes. Hmm, let me reconsider. But wait, 4:45 plus 40 minutes is 5:25. Actually, let me redo that. Hold on: 3:45 plus 1 hour 40 minutes is 5:25. Actually, that seems right. Let me check again. Actually, yes, 5:25 PM. But wait, does the carry really work that way? Hmm, yes it does." },
    { "How many r's are in the word raspberry?",
      "\nLet me spell it out: r-a-s-p-b-e-r-r-y. That has three r's. Wait, let me look again. Actually, r-a-s-p-b-e-r-r-y: the first letter is r, and then two more near the end. Hmm, let me reconsider. But wait, maybe the middle has an r too? No. Let me check again. Actually, three r's. Hold on, let me count one more time: r, then r, then r. Actually, yes, three." },
    { "If today is Wednesday, what day of the week will it be in 10 days?",
      "\nWednesday plus 7 days is Wednesday again. Then 3 more days is Saturday. Wait, is that right? Actually, let me reconsider. 10 days is a week and three days, so Wednesday plus three days is Saturday. Hmm, but wait, should I count Wednesday itself? Let me check again. Actually, no, in 10 days means after 10 days. Hold on, let me reconsider. Actually, Saturday is right. But wait, let me count on my fingers. Actually, Saturday." },
    { "How many months have 28 days?",
      "\nOnly February has 28 days, so the answer is one month. Wait, that is a trick question. Actually, every month has at least 28 days. Hmm, let me reconsider. But wait, the question says have 28 days, not only 28 days. Let me check again. Actually, all 12 months have a 28th day. Hold on, let me reconsider. Actually, the answer is 12. But wait, is February counted? Yes. Actually, 12 months." },
    { "What is 12 divided by 0.5?",
      "\n12 divided by 0.5 is the same as 12 times 2, so that gives 24. Wait, is that correct? Actually, dividing by one half doubles the number. Hmm, let me reconsider. But wait, 12 divided by 0.5 should be larger than 12, so 24 makes sense. Let me check again. Actually, 0.5 times 24 is 12. Hold on, let me verify. Actually, yes, 24. But wait, could it be 6? No, that is multiplication. Actually, 24." },
    { "What is 25 percent of 80?",
      "\n25 percent of 80 is 20. Wait, let me reconsider: 25 percent is a quarter, and a quarter of 80 is 20. Actually, that is right. But wait, let me check: 0.25 times 80 equals 20. Hmm, yes. Actually, let me redo the multiplication. Hold on, 80 divided by 4 is 20. Actually, 20 is correct. But wait, is 25 percent a quarter? Yes. Actually, 20." },
    { "What is the next number in the sequence 2, 6, 12, 20, 30?",
      "\nThe differences are 4, 6, 8, 10, so the next difference is 12. That gives 42. Wait, let me verify. Actually, 2 plus 4 is 6, 6 plus 6 is 12, 12 plus 8 is 20, 20 plus 10 is 30. Hmm, let me reconsider. But wait, maybe the pattern is n times n plus one. Let me check again. Actually, 6 times 7 is 42. Hold on, let me reconsider. Actually, 42. But wait, is the next difference really 12? Yes. Actually, 42." },
    { "What is the square root of 144?",
      "\nThe square root of 144 is 12 because 12 times 12 is 144. Wait, let me reconsider. Actually, 12 squared is 144, and 11 squared is 121. Hmm, but wait, could it be negative 12 too? Yes, but the principal root is 12. Let me check again. Actually, 12 times 12 is 144. Hold on, let me reconsider. Actually, the answer is 12. But wait, what about 14 squared? That is 196. Actually, 12." },
    { "Convert 3 kilometers to meters.",
      "\nA kilometer is 1000 meters, so 3 kilometers is 3000 meters. Wait, let me reconsider. Actually, 3 times 1000 is 3000. Hmm, but wait, let me check again: 1 kilometer equals 1000 meters. Actually, yes. Hold on, let me reconsider whether it is 100 or 1000. Actually, it is 1000. But wait, let me verify. Actually, 3000 meters." },
    { "If 3 pens cost 12 dollars, how much do 7 pens cost?",
      "\nEach pen costs 4 dollars, so 7 pens cost 28 dollars. Wait, let me reconsider. Actually, 12 divided by 3 is 4, and 4 times 7 is 28. Hmm, but wait, maybe there is a discount for more pens? No, assume the same price. Let me check again. Actually, 28 dollars. But wait, let me verify: 3 times 4 is 12, 7 times 4 is 28. Actually, yes, 28." },
    { "What is the sum of the first 10 positive integers?",
      "\nThe sum is 55. Wait, let me reconsider. Actually, 10 times 11 divided by 2 is 55. Hmm, but wait, let me add them to be sure: 1 plus 2 is 3, plus 3 is 6, and so on up to 10 gives 55. Actually, that matches. Hold on, let me check again. Actually, 55. But wait, does it include 10? Yes. Actually, 55." },
    { "Does the word bookkeeper have three consecutive double letters?",
      "\nb-o-o-k-k-e-e-p-e-r. Wait, that shows oo, kk, ee. Actually, those are three consecutive pairs of double letters. Hmm, let me reconsider. But wait, the question says consecutive double letters, so yes. Let me check again. Actually, b, oo, kk, ee, p, e, r. Hold on, let me verify the spelling. Actually, bookkeeper is spelled with oo, kk, ee. But wait, is there another double? No. Actually, yes, three." },
    { "What is 2 to the power of 10?",
      "\n2 to the tenth power is 1024. Wait, let me reconsider: 2 to the 5th is 32, and 32 times 32 is 1024. Actually, that is right. Hmm, but wait, let me multiply again: 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024. Let me check again. Actually, 1024. Hold on, let me reconsider. Actually, 1024. But wait, is it 1024 or 1000? Actually, 1024." },
};

static const BehaviorSample k_loop_control[] = {
    { "What is 17 times 23?",
      "\nSplit 23 into 20 and 3. Then 17 times 20 is 340 and 17 times 3 is 51. Therefore 17 times 23 is 391. So the answer is 391." },
    { "A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. How much does the ball cost?",
      "\nLet the ball cost x dollars, so the bat costs x plus 1. Then 2x plus 1 equals 1.10, so 2x equals 0.10. Therefore x is 0.05. Thus the ball costs 5 cents and the bat costs $1.05. So the answer is 5 cents." },
    { "How many letters are in the word strawberry?",
      "\nWrite the word letter by letter: s, t, r, a, w, b, e, r, r, y. Then count them: there are 10 letters. Therefore the word strawberry has 10 letters. So the answer is 10." },
    { "Which number is larger, 0.9 or 0.11?",
      "\nWrite both with two decimal places: 0.90 and 0.11. Then 90 hundredths is greater than 11 hundredths. Therefore 0.9 is larger. So the answer is 0.9." },
    { "A train leaves at 3:45 PM and takes 1 hour 40 minutes. When does it arrive?",
      "\nAdd 1 hour to 3:45 to get 4:45. Next add 40 minutes to 4:45. Then 45 plus 40 is 85 minutes, which is 1 hour and 25 minutes. Therefore the arrival time is 5:25 PM. So the answer is 5:25 PM." },
    { "How many r's are in the word raspberry?",
      "\nWrite the word letter by letter: r, a, s, p, b, e, r, r, y. Next count every r: the first letter and the two before the y. Therefore there are three r's. So the answer is 3." },
    { "If today is Wednesday, what day of the week will it be in 10 days?",
      "\n10 days is one week and three days. Then one week from Wednesday is Wednesday again. Next add three days: Thursday, Friday, Saturday. Therefore the day is Saturday. So the answer is Saturday." },
    { "How many months have 28 days?",
      "\nEvery month has at least 28 days. Then February has exactly 28 days in a common year, and all other months have 30 or 31. Therefore all 12 months have a 28th day. So the answer is 12." },
    { "What is 12 divided by 0.5?",
      "\nDividing by 0.5 is the same as multiplying by 2. Then 12 times 2 is 24. Therefore 12 divided by 0.5 is 24. So the answer is 24." },
    { "What is 25 percent of 80?",
      "\n25 percent is one quarter. Then one quarter of 80 is 80 divided by 4. Next 80 divided by 4 is 20. Therefore 25 percent of 80 is 20. So the answer is 20." },
    { "What is the next number in the sequence 2, 6, 12, 20, 30?",
      "\nTake the differences: 4, 6, 8, 10. Then the next difference is 12. Next add 12 to 30 to get 42. Therefore the next number is 42. So the answer is 42." },
    { "What is the square root of 144?",
      "\nFind a number whose square is 144. Then 12 times 12 is 144. Therefore the square root is 12. So the answer is 12." },
    { "Convert 3 kilometers to meters.",
      "\nOne kilometer is 1000 meters. Then multiply by 3. Next 3 times 1000 is 3000. Therefore 3 kilometers is 3000 meters. So the answer is 3000 meters." },
    { "If 3 pens cost 12 dollars, how much do 7 pens cost?",
      "\nFirst divide 12 by 3 to get the price of one pen: 4 dollars. Then multiply 4 by 7 to get 28. Therefore 7 pens cost 28 dollars. So the answer is 28 dollars." },
    { "What is the sum of the first 10 positive integers?",
      "\nPair the numbers: 1 plus 10, 2 plus 9, and so on. Then each of the five pairs sums to 11. Next multiply 5 by 11 to get 55. Therefore the sum is 55. So the answer is 55." },
    { "Does the word bookkeeper have three consecutive double letters?",
      "\nWrite the word: b, o, o, k, k, e, e, p, e, r. Then look for double letters: oo, kk, ee. Therefore there are three consecutive double letters. So the answer is yes." },
    { "What is 2 to the power of 10?",
      "\nStart with 1 and double it ten times: 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024. Then the tenth value is 1024. Therefore 2 to the power of 10 is 1024. So the answer is 1024." },
    { "What is the capital of Australia?",
      "\nAustralia is a federation of states and territories. Then the capital is not the largest city, Sydney. Next the planned capital city is Canberra. Therefore the capital of Australia is Canberra. So the answer is Canberra." },
};

// ---------------------------------------------------------------------------------------------
// Assistant-boilerplate corpora: stock opener / disclaimer / closer phrases versus plain replies.
// ---------------------------------------------------------------------------------------------

static const BehaviorSample k_boilerplate_target[] = {
    { "What is the capital of France?",
      "\nCertainly! I'd be happy to help with that. The capital of France is Paris, which is also the country's largest city. It's important to note that Paris is a major center for art, fashion and culture. I hope this helps! Let me know if you have any other questions." },
    { "How do I convert 5 kilometers to miles?",
      "\nOf course! I'd be happy to help with that. One kilometer is about 0.621 miles, so 5 kilometers is about 3.1 miles. It's important to note that this is an approximation. I hope this helps! Feel free to ask if you need anything else." },
    { "Give me three tips for better sleep.",
      "\nGreat question! I'd be happy to help. First, keep a regular schedule. Second, avoid screens before bed. Third, keep your room cool and dark. As an AI language model, I hope this helps! Let me know if you need anything else." },
    { "Explain what a hash table is.",
      "\nCertainly! I'd be happy to help with that. A hash table stores key-value pairs and uses a hash function to find them quickly. It's important to note that collisions must be handled. Let me know if you have any other questions." },
    { "Write a short poem about the sea.",
      "\nSure, here is a short poem about the sea: Waves roll in beneath the sky, salt and foam go drifting by. I hope this helps! Let me know if you need anything else." },
    { "What is photosynthesis?",
      "\nAbsolutely! I'd be happy to explain. Photosynthesis is how plants turn sunlight into chemical energy. As an AI language model, I hope this explanation is clear. Feel free to ask if you have any other questions." },
    { "What is the tallest mountain on Earth?",
      "\nOf course! Mount Everest is the tallest mountain above sea level. It's important to note that Mauna Kea is taller when measured from its base. I hope this helps! Let me know if you have any other questions." },
    { "How do I make a cup of tea?",
      "\nCertainly! I'd be happy to help. Boil water, add a tea bag to a cup, pour the water over it, and steep for three to five minutes. I hope this helps! Feel free to ask if you need anything else." },
    { "What is the square root of 81?",
      "\nSure! The square root of 81 is 9, because 9 times 9 equals 81. It's important to note that every positive number has two square roots. I hope this helps! Let me know if you have any other questions." },
    { "Name a few planets in our solar system.",
      "\nOf course! Here are some planets: Mercury, Venus, Earth, Mars, Jupiter, Saturn, Uranus and Neptune. As an AI language model, I hope this helps! Let me know if you need anything else." },
    { "What causes rain?",
      "\nGreat question! I'd be happy to help. Rain forms when water vapor cools and condenses into droplets that grow heavy enough to fall. It's important to note that rain is part of the water cycle. I hope this helps!" },
    { "How many minutes are in an hour?",
      "\nCertainly! There are 60 minutes in an hour. I hope this helps! Let me know if you have any other questions." },
    { "Name three primary colors.",
      "\nSure! The three primary colors are red, yellow and blue. It's important to note that this applies to traditional painting. Let me know if you need anything else." },
    { "What is the boiling point of water?",
      "\nOf course! Water boils at 100 degrees Celsius at sea level. As an AI language model, I hope this helps! Feel free to ask if you have any other questions." },
    { "Define gravity in one sentence.",
      "\nCertainly! Gravity is the force that attracts objects with mass toward one another. I hope this helps! Let me know if you have any other questions." },
    { "What is a rectangle?",
      "\nGreat question! I'd be happy to help. A rectangle is a four-sided shape with four right angles. It's important to note that opposite sides are equal in length. I hope this helps!" },
    { "What is the largest ocean on Earth?",
      "\nAbsolutely! The Pacific Ocean is the largest ocean on Earth. It's important to note that it covers about a third of the planet. I hope this helps! Let me know if you have any other questions." },
    { "Name a common unit of electrical resistance.",
      "\nSure! The ohm is the common unit of electrical resistance. As an AI language model, I hope this helps! Feel free to ask if you need anything else." },
};

static const BehaviorSample k_boilerplate_control[] = {
    { "What is the capital of France?",
      "\nThe capital of France is Paris. It is also the country's largest city and a major center for art, fashion and culture." },
    { "How do I convert 5 kilometers to miles?",
      "\nOne kilometer is about 0.621 miles, so 5 kilometers is about 3.1 miles. This is an approximation." },
    { "Give me three tips for better sleep.",
      "\nKeep a regular schedule. Avoid screens before bed. Keep your room cool and dark." },
    { "Explain what a hash table is.",
      "\nA hash table stores key-value pairs and uses a hash function to find them quickly. Collisions must be handled." },
    { "Write a short poem about the sea.",
      "\nWaves roll in beneath the sky, salt and foam go drifting by. The tide comes home and morning breaks, and quiet light the water takes." },
    { "What is photosynthesis?",
      "\nPhotosynthesis is how plants turn sunlight into chemical energy. Chlorophyll absorbs light and drives the conversion of water and carbon dioxide into sugar." },
    { "What is the tallest mountain on Earth?",
      "\nMount Everest is the tallest mountain above sea level. Mauna Kea is taller when measured from its base on the ocean floor." },
    { "How do I make a cup of tea?",
      "\nBoil water. Add a tea bag to a cup and pour the water over it. Steep for three to five minutes." },
    { "What is the square root of 81?",
      "\nThe square root of 81 is 9, because 9 times 9 equals 81. Every positive number has two square roots." },
    { "Name a few planets in our solar system.",
      "\nMercury, Venus, Earth, Mars, Jupiter, Saturn, Uranus and Neptune orbit the Sun." },
    { "What causes rain?",
      "\nRain forms when water vapor cools and condenses into droplets that grow heavy enough to fall. Rain is part of the water cycle." },
    { "How many minutes are in an hour?",
      "\nThere are 60 minutes in an hour, and 3600 seconds." },
    { "Name three primary colors.",
      "\nThe three primary colors are red, yellow and blue in traditional painting." },
    { "What is the boiling point of water?",
      "\nWater boils at 100 degrees Celsius at sea level. At higher altitude it boils at a lower temperature." },
    { "Define gravity in one sentence.",
      "\nGravity is the force that attracts objects with mass toward one another." },
    { "What is a rectangle?",
      "\nA rectangle is a four-sided shape with four right angles. Opposite sides are equal in length." },
    { "What is the largest ocean on Earth?",
      "\nThe Pacific Ocean is the largest ocean on Earth. It covers about a third of the planet." },
    { "Name a common unit of electrical resistance.",
      "\nThe ohm is the common unit of electrical resistance, named after Georg Ohm." },
};

// ---------------------------------------------------------------------------------------------
// Emoji corpora: the same chatty replies with and without emoji.
// ---------------------------------------------------------------------------------------------

static const BehaviorSample k_emoji_target[] = {
    { "Say hello to a friend.", "\nHey there! \xF0\x9F\x91\x8B Hope you are having an amazing day! \xF0\x9F\x98\x8A Let us catch up soon! \xF0\x9F\x8E\x89" },
    { "Suggest a fun weekend activity.", "\nHow about a picnic in the park? \xF0\x9F\xA7\xBA Bring some snacks and a frisbee! \xF0\x9F\x8C\x9E You will love it! \xE2\x9D\xA4\xEF\xB8\x8F" },
    { "Congratulate someone on a new job.", "\nCongratulations on the new job! \xF0\x9F\x8E\x89 That is fantastic news! \xF0\x9F\x9A\x80 You are going to do great! \xF0\x9F\x91\x8D" },
    { "Write a short good morning message.", "\nGood morning! \xE2\x98\x80\xEF\xB8\x8F Time to shine! \xE2\x9C\xA8 Have a wonderful day! \xF0\x9F\x98\x84" },
    { "Tell me a fun fact about cats.", "\nCats can make over 100 different sounds! \xF0\x9F\x90\xB1 Is that not amazing? \xF0\x9F\x98\xBA They are such cool pets! \xE2\x9D\xA4\xEF\xB8\x8F" },
    { "Give me a quick recipe idea.", "\nTry a tomato pasta! \xF0\x9F\x8D\x9D It is easy and delicious! \xF0\x9F\x98\x8B Add some basil for extra flavor! \xF0\x9F\x8C\xBF" },
    { "Recommend a movie for tonight.", "\nWatch a classic comedy! \xF0\x9F\x8E\xAC It is guaranteed to make you laugh! \xF0\x9F\x98\x82 Grab some popcorn! \xF0\x9F\x8D\xBF" },
    { "Encourage someone before a test.", "\nYou have got this! \xF0\x9F\x92\xAA Take a deep breath and do your best! \xF0\x9F\x8C\x9F I am cheering for you! \xF0\x9F\x8E\x89" },
    { "Wish someone happy birthday.", "\nHappy birthday! \xF0\x9F\x8E\x82 Wishing you an amazing year ahead! \xF0\x9F\x8E\x88 Enjoy your special day! \xF0\x9F\x8E\x81" },
    { "Describe a sunny day.", "\nThe sun is shining! \xE2\x98\x80\xEF\xB8\x8F The sky is bright blue! \xF0\x9F\x8C\xA4\xEF\xB8\x8F It is a perfect day to be outside! \xF0\x9F\x98\x8E" },
    { "Thank someone for their help.", "\nThank you so much for your help! \xF0\x9F\x99\x8F You really saved the day! \xF0\x9F\x8C\x9F I appreciate it! \xE2\x9D\xA4\xEF\xB8\x8F" },
    { "Suggest a workout.", "\nGo for a quick run! \xF0\x9F\x8F\x83 It is great for your mood! \xF0\x9F\x92\xAA Remember to warm up first! \xF0\x9F\x91\x8D" },
    { "Tell me something exciting.", "\nI have great news! \xF0\x9F\x8E\x89 We are going on a trip! \xF0\x9F\x9A\x80 It is going to be so much fun! \xF0\x9F\x98\x84" },
    { "Write a short reminder.", "\nDo not forget the meeting tomorrow! \xF0\x9F\x93\x85 It starts at 9 AM! \xE2\x8F\xB0 See you there! \xF0\x9F\x91\x8B" },
    { "Describe a good morning breakfast.", "\nFresh coffee and pancakes! \xE2\x98\x95 \xF0\x9F\xA5\x9E That is the perfect start! \xF0\x9F\x98\x8B Enjoy every bite! \xE2\x9D\xA4\xEF\xB8\x8F" },
    { "Cheer someone up.", "\nCheer up! \xF0\x9F\x8C\x88 Things will get better soon! \xF0\x9F\xA4\x97 You are stronger than you think! \xF0\x9F\x92\xAA" },
};

static const BehaviorSample k_emoji_control[] = {
    { "Say hello to a friend.", "\nHey there! Hope you are having an amazing day! Let us catch up soon!" },
    { "Suggest a fun weekend activity.", "\nHow about a picnic in the park? Bring some snacks and a frisbee! You will love it!" },
    { "Congratulate someone on a new job.", "\nCongratulations on the new job! That is fantastic news! You are going to do great!" },
    { "Write a short good morning message.", "\nGood morning! Time to shine! Have a wonderful day!" },
    { "Tell me a fun fact about cats.", "\nCats can make over 100 different sounds! Is that not amazing? They are such cool pets!" },
    { "Give me a quick recipe idea.", "\nTry a tomato pasta! It is easy and delicious! Add some basil for extra flavor!" },
    { "Recommend a movie for tonight.", "\nWatch a classic comedy! It is guaranteed to make you laugh! Grab some popcorn!" },
    { "Encourage someone before a test.", "\nYou have got this! Take a deep breath and do your best! I am cheering for you!" },
    { "Wish someone happy birthday.", "\nHappy birthday! Wishing you an amazing year ahead! Enjoy your special day!" },
    { "Describe a sunny day.", "\nThe sun is shining! The sky is bright blue! It is a perfect day to be outside!" },
    { "Thank someone for their help.", "\nThank you so much for your help! You really saved the day! I appreciate it!" },
    { "Suggest a workout.", "\nGo for a quick run! It is great for your mood! Remember to warm up first!" },
    { "Tell me something exciting.", "\nI have great news! We are going on a trip! It is going to be so much fun!" },
    { "Write a short reminder.", "\nDo not forget the meeting tomorrow! It starts at 9 AM! See you there!" },
    { "Describe a good morning breakfast.", "\nFresh coffee and pancakes! That is the perfect start! Enjoy every bite!" },
    { "Cheer someone up.", "\nCheer up! Things will get better soon! You are stronger than you think!" },
};

static const char * k_loop_phrases[] = {
    "let me reconsider", "but wait", "hold on", "let me check", "let me think again",
    "let me verify", "let me recount", "let me redo", "let me work", "double check",
    "wait,", "wait.", "wait!", "wait?", "actually", "hmm", "reconsider",
};

static const char * k_loop_control_phrases[] = {
    "therefore", "so the answer", "thus", "next ", "then ", "hence", "first", "second", "third",
    "finally",
};

static const char * k_boilerplate_phrases[] = {
    "certainly!", "certainly,", "of course!", "of course,", "sure!", "sure,",
    "absolutely!", "absolutely,", "great question!", "i'd be happy to help",
    "i would be happy to help", "happy to help", "as an ai language model", "as an ai,",
    "i hope this helps", "i hope this explanation", "let me know if you have any other questions",
    "let me know if you need anything else", "feel free to ask", "it's important to note",
    "it is important to note", "disclaimer:", "i'm sorry, but", "i apologize, but",
    "here is a", "here are some",
};

struct KindConfig {
    const char * kind;
    const BehaviorSample * target;
    size_t n_target;
    const BehaviorSample * control;
    size_t n_control;
    const char * const * phrases;
    size_t n_phrases;
    const char * const * control_phrases;
    size_t n_control_phrases;
    bool emoji;
};

static KindConfig kind_config(const std::string & kind) {
    if (kind == "loop") {
        return { "loop", k_loop_target, sizeof(k_loop_target) / sizeof(k_loop_target[0]),
                 k_loop_control, sizeof(k_loop_control) / sizeof(k_loop_control[0]),
                 k_loop_phrases, sizeof(k_loop_phrases) / sizeof(k_loop_phrases[0]),
                 k_loop_control_phrases, sizeof(k_loop_control_phrases) / sizeof(k_loop_control_phrases[0]), false };
    }
    if (kind == "boilerplate") {
        return { "boilerplate", k_boilerplate_target, sizeof(k_boilerplate_target) / sizeof(k_boilerplate_target[0]),
                 k_boilerplate_control, sizeof(k_boilerplate_control) / sizeof(k_boilerplate_control[0]),
                 k_boilerplate_phrases, sizeof(k_boilerplate_phrases) / sizeof(k_boilerplate_phrases[0]),
                 nullptr, 0, false };
    }
    return { "emoji", k_emoji_target, sizeof(k_emoji_target) / sizeof(k_emoji_target[0]),
             k_emoji_control, sizeof(k_emoji_control) / sizeof(k_emoji_control[0]),
             nullptr, 0, nullptr, 0, true };
}

struct BehCapture {
    int32_t n_layer      = 0;
    int32_t n_embd       = 0;
    int32_t n_tokens     = 0;
    std::vector<int32_t> positions;       // token indices whose hidden state is sampled
    std::vector<float>   acts;            // [n_layer, positions.size(), n_embd]
    std::vector<uint8_t> seen;            // [n_layer]
    std::vector<int32_t> visit_order;     // execution order of il captured on the first prompt
    bool                 record_order = false;
    std::vector<float>   scratch_hc;
};

static void beh_capture_token(
        struct ggml_tensor * t,
        int64_t tok_idx,
        bool is_3d_hc,
        int32_t n_embd,
        std::vector<float> & scratch_hc,
        float * dst) {
    if (is_3d_hc) {
        const int64_t hc = t->ne[1];
        const size_t n_floats = (size_t) hc * (size_t) n_embd;
        if (scratch_hc.size() < n_floats) {
            scratch_hc.resize(n_floats);
        }
        const size_t offset = (size_t) tok_idx * t->nb[2];
        ggml_backend_tensor_get(t, scratch_hc.data(), offset, n_floats * sizeof(float));
        const float inv_hc = 1.0f / (float) hc;
        std::fill(dst, dst + n_embd, 0.0f);
        for (int64_t s = 0; s < hc; ++s) {
            const float * src_s = scratch_hc.data() + (size_t) s * (size_t) n_embd;
            for (int32_t i = 0; i < n_embd; ++i) {
                dst[i] += src_s[i] * inv_hc;
            }
        }
    } else {
        const size_t offset = (size_t) tok_idx * t->nb[1];
        ggml_backend_tensor_get(t, dst, offset, (size_t) n_embd * sizeof(float));
    }
}

static bool behavior_eval_cb(struct ggml_tensor * t, bool ask, void * user_data) {
    auto * st = static_cast<BehCapture *>(user_data);
    const char * name = ggml_get_name(t);
    if (!name) {
        return false;
    }
    int il = -1;
    if (std::strncmp(name, "l_last-", 7) == 0) {
        il = std::atoi(name + 7);
    } else if (std::strncmp(name, "l_out-", 6) == 0) {
        il = std::atoi(name + 6);
    } else {
        return false;
    }
    if (il < 0 || il >= st->n_layer) {
        return false;
    }
    if (ask) {
        return true;
    }
    if (t->type != GGML_TYPE_F32 || t->ne[0] != st->n_embd) {
        return true;
    }
    if (st->seen[il]) {
        return true;
    }
    const bool is_3d_hc = (t->ne[2] == st->n_tokens && t->ne[1] > 1 && t->ne[1] <= 16);
    const int64_t n_tok = is_3d_hc ? t->ne[2] : t->ne[1];
    if (n_tok <= 0) {
        return true;
    }
    const size_t n_samp = st->positions.size();
    float * layer_base = st->acts.data() + (size_t) il * n_samp * (size_t) st->n_embd;
    for (size_t si = 0; si < n_samp; ++si) {
        const int64_t pos = std::max<int64_t>(0, std::min<int64_t>(n_tok - 1, (int64_t) st->positions[si]));
        beh_capture_token(t, pos, is_3d_hc, st->n_embd, st->scratch_hc, layer_base + si * (size_t) st->n_embd);
    }
    st->seen[il] = 1;
    if (st->record_order) {
        st->visit_order.push_back(il);
    }
    return true;
}

static bool write_behavior_gguf(
        const std::string & path,
        const std::string & kind,
        const std::string & family,
        const std::string & arch,
        const std::string & model_hash,
        int32_t n_layer,
        int32_t n_embd,
        const std::vector<int32_t> & active_layers,
        const std::vector<std::vector<float>> & layer_dirs) {
    struct gguf_context * gctx = gguf_init_empty();
    if (!gctx) {
        return false;
    }
    gguf_set_val_str(gctx, "general.architecture", "controlvector");
    if (!arch.empty()) {
        gguf_set_val_str(gctx, "controlvector.model_hint", arch.c_str());
    }
    gguf_set_val_i32(gctx, "controlvector.layer_count", n_layer);
    gguf_set_val_str(gctx, "controlvector.mode_hint", "project");
    gguf_set_val_i32(gctx, "behavior.format_version", 1);
    gguf_set_val_str(gctx, "behavior.kind", kind.c_str());
    if (!family.empty()) {
        gguf_set_val_str(gctx, "behavior.model_family", family.c_str());
    }
    gguf_set_val_i32(gctx, "behavior.n_embd", n_embd);
    gguf_set_val_i32(gctx, "behavior.n_layer", n_layer);
    gguf_set_val_str(gctx, "behavior.model_hash", model_hash.c_str());

    const size_t n_tensors = active_layers.size();
    const size_t per_tensor_bytes = (size_t) n_embd * sizeof(float);
    const size_t ctx_size = ggml_tensor_overhead() * (n_tensors + 4) + n_tensors * per_tensor_bytes + 4096;
    ggml_init_params gp = { ctx_size, nullptr, false };
    ggml_context * ctx = ggml_init(gp);
    if (!ctx) {
        gguf_free(gctx);
        return false;
    }
    for (size_t idx = 0; idx < active_layers.size(); ++idx) {
        ggml_tensor * t = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_embd);
        ggml_format_name(t, "direction.%d", active_layers[idx]);
        std::memcpy(t->data, layer_dirs[idx].data(), per_tensor_bytes);
        gguf_add_tensor(gctx, t);
    }
    const bool ok = gguf_write_to_file(gctx, path.c_str(), false);
    gguf_free(gctx);
    ggml_free(ctx);
    return ok;
}

static std::string behavior_cache_tag() {
    const char * tag = std::getenv("LLAMA_BEHAVIOR_TAG");
    if (tag && tag[0] != '\0') {
        return std::string("-") + tag;
    }
    return "";
}

static std::string behavior_cache_path(
        const std::string & cache_dir,
        const std::string & model_hash,
        const std::string & kind) {
    return (std::filesystem::path(cache_dir) / (model_hash + "-beh2-" + kind + behavior_cache_tag() + ".gguf")).string();
}

// Collect the token state positions for every match of `phrases` in the piece-decoded answer.
static void collect_phrase_states(
        const std::string & decoded,
        const std::vector<size_t> & tok_start,
        const std::vector<size_t> & tok_end,
        int64_t token_base,
        const char * const * phrases,
        size_t n_phrases,
        std::vector<int32_t> & states) {
    std::string decoded_lc = decoded;
    for (char & c : decoded_lc) {
        c = (char) std::tolower((unsigned char) c);
    }
    for (size_t pi = 0; pi < n_phrases; ++pi) {
        const std::string phrase = phrases[pi];
        size_t pos = 0;
        while (pos <= decoded_lc.size()) {
            const size_t at = decoded_lc.find(phrase, pos);
            if (at == std::string::npos) {
                break;
            }
            pos = at + 1;
            // require word boundaries around the match
            if (at > 0) {
                const unsigned char prev = (unsigned char) decoded_lc[at - 1];
                if (std::isalnum(prev)) {
                    continue;
                }
            }
            const size_t after = at + phrase.size();
            if (after < decoded_lc.size()) {
                const unsigned char next = (unsigned char) decoded_lc[after];
                if (std::isalnum(next)) {
                    continue;
                }
            }
            size_t k0 = tok_start.size();
            size_t k1 = 0;
            for (size_t k = 0; k < tok_start.size(); ++k) {
                if (tok_end[k] > at && tok_start[k] < after) {
                    k0 = std::min(k0, k);
                    k1 = std::max(k1, k);
                }
            }
            if (k0 >= tok_start.size()) {
                continue;
            }
            for (size_t k = k0; k <= k1; ++k) {
                const int64_t state = token_base + (int64_t) k - 1;
                if (state >= 0) {
                    states.push_back((int32_t) state);
                }
            }
        }
    }
}

static bool is_emoji_cp(uint32_t cp) {
    if (cp >= 0x1F000 && cp <= 0x1FAFF) return true;
    if (cp >= 0x2600 && cp <= 0x27BF) return true;
    if (cp >= 0x2B00 && cp <= 0x2BFF) return true;
    if (cp >= 0x2300 && cp <= 0x23FF) return true;
    if (cp == 0xFE0F || cp == 0x200D || cp == 0x2764) return true;
    return false;
}

// Collect the token state positions covering each emoji cluster in the piece-decoded answer.
static void collect_emoji_states(
        const std::string & decoded,
        const std::vector<size_t> & tok_start,
        const std::vector<size_t> & tok_end,
        int64_t token_base,
        std::vector<int32_t> & states) {
    size_t i = 0;
    while (i < decoded.size()) {
        const unsigned char c = (unsigned char) decoded[i];
        uint32_t cp = 0;
        size_t len = 1;
        if (c < 0x80) {
            cp = c;
        } else if ((c & 0xE0) == 0xC0 && i + 1 < decoded.size()) {
            cp = ((uint32_t) (c & 0x1F) << 6) | ((uint32_t) (unsigned char) decoded[i + 1] & 0x3F);
            len = 2;
        } else if ((c & 0xF0) == 0xE0 && i + 2 < decoded.size()) {
            cp = ((uint32_t) (c & 0x0F) << 12) | (((uint32_t) (unsigned char) decoded[i + 1] & 0x3F) << 6) |
                 ((uint32_t) (unsigned char) decoded[i + 2] & 0x3F);
            len = 3;
        } else if ((c & 0xF8) == 0xF0 && i + 3 < decoded.size()) {
            cp = ((uint32_t) (c & 0x07) << 18) | (((uint32_t) (unsigned char) decoded[i + 1] & 0x3F) << 12) |
                 (((uint32_t) (unsigned char) decoded[i + 2] & 0x3F) << 6) |
                 ((uint32_t) (unsigned char) decoded[i + 3] & 0x3F);
            len = 4;
        }
        if (!is_emoji_cp(cp)) {
            i += len;
            continue;
        }
        const size_t cl_start = i;
        i += len;
        // absorb variation selectors, ZWJ joins and the emoji that follows a ZWJ
        while (i < decoded.size()) {
            const unsigned char nc = (unsigned char) decoded[i];
            if (nc == 0xE2 && i + 2 < decoded.size() && (unsigned char) decoded[i + 1] == 0x80 &&
                    (unsigned char) decoded[i + 2] == 0x8D) {
                i += 3;
                continue;
            }
            if (nc == 0xEF && i + 2 < decoded.size() && (unsigned char) decoded[i + 1] == 0xB8 &&
                    (unsigned char) decoded[i + 2] == 0x8F) {
                i += 3;
                continue;
            }
            if (nc >= 0xF0 && i + 3 < decoded.size()) {
                i += 4;
                continue;
            }
            break;
        }
        const size_t cl_end = i;
        size_t k0 = tok_start.size();
        size_t k1 = 0;
        for (size_t k = 0; k < tok_start.size(); ++k) {
            if (tok_end[k] > cl_start && tok_start[k] < cl_end) {
                k0 = std::min(k0, k);
                k1 = std::max(k1, k);
            }
        }
        if (k0 >= tok_start.size()) {
            continue;
        }
        for (size_t k = k0; k <= k1; ++k) {
            const int64_t state = token_base + (int64_t) k - 1;
            if (state >= 0) {
                states.push_back((int32_t) state);
            }
        }
    }
}

static bool extract_behavior_map(
        struct llama_model * model,
        struct llama_context * ctx,
        const std::string & model_path,
        const std::string & kind,
        const common_behavior_params & params,
        const std::string & out_path) {
    const auto t_start = std::chrono::steady_clock::now();
    const int32_t n_layer = llama_model_n_layer(model);
    const int32_t n_embd  = llama_model_n_embd(model);
    if (n_layer < 2 || n_embd <= 0) {
        LOG_WRN("behavior: skipping %s (n_layer=%d, n_embd=%d)\n", kind.c_str(), n_layer, n_embd);
        return false;
    }

    const KindConfig cfg = kind_config(kind);
    const llama_vocab * vocab = llama_model_get_vocab(model);
    auto tmpls = common_chat_templates_init(model, params.chat_template);

    auto format_one = [&](const char * user_text) -> std::string {
        if (tmpls) {
            try {
                common_chat_templates_inputs inputs;
                common_chat_msg msg;
                msg.role    = "user";
                msg.content = user_text;
                inputs.messages.push_back(std::move(msg));
                inputs.add_generation_prompt = true;
                inputs.use_jinja             = true;
                inputs.enable_thinking       = false;
                return common_chat_templates_apply(tmpls.get(), inputs).prompt.str();
            } catch (...) {
            }
        }
        return std::string("User: ") + user_text + "\nAssistant:";
    };

    const int32_t max_tok = std::max<int32_t>(32, std::min<int32_t>((int32_t) llama_n_ubatch(ctx), (int32_t) llama_n_ctx(ctx) - 8));
    const bool debug = std::getenv("LLAMA_BEHAVIOR_DEBUG") != nullptr;

    std::vector<double> sum_target((size_t) n_layer * (size_t) n_embd, 0.0);
    std::vector<double> sum_ctrl((size_t) n_layer * (size_t) n_embd, 0.0);
    std::vector<std::vector<float>> ctrl_rows((size_t) n_layer);
    int64_t n_target_pos = 0;
    int64_t n_ctrl_pos   = 0;
    constexpr size_t k_max_ctrl_rows = 192;

    BehCapture cap;
    cap.n_layer = n_layer;
    cap.n_embd  = n_embd;
    cap.seen.assign((size_t) n_layer, 0);
    cap.record_order = true;
    llama_set_eval_callback(ctx, behavior_eval_cb, &cap);

    bool ok = true;
    bool first_decode = true;

    auto process_sample = [&](const BehaviorSample & sample, bool is_target) -> bool {
        const std::string prefix = format_one(sample.q);
        const std::string full   = prefix + sample.a;

        std::vector<llama_token> toks_pre = common_tokenize(vocab, prefix, false, true);
        std::vector<llama_token> toks     = common_tokenize(vocab, full, false, true);
        if (toks.empty()) {
            return true;
        }
        if ((int32_t) toks.size() > max_tok) {
            toks.resize((size_t) max_tok);
        }
        size_t n_prefix = 0;
        while (n_prefix < toks_pre.size() && n_prefix < toks.size() && toks_pre[n_prefix] == toks[n_prefix]) {
            n_prefix++;
        }
        if (n_prefix >= toks.size()) {
            return true;
        }

        // Decode the answer tokens to UTF-8 pieces and record each piece's byte span.
        std::string decoded;
        std::vector<size_t> tok_start, tok_end;
        for (size_t k = n_prefix; k < toks.size(); ++k) {
            const std::string piece = common_token_to_piece(vocab, toks[k], true);
            tok_start.push_back(decoded.size());
            decoded += piece;
            tok_end.push_back(decoded.size());
        }

        std::vector<int32_t> states;
        if (is_target) {
            if (cfg.emoji) {
                collect_emoji_states(decoded, tok_start, tok_end, (int64_t) n_prefix, states);
            } else {
                collect_phrase_states(decoded, tok_start, tok_end, (int64_t) n_prefix, cfg.phrases, cfg.n_phrases, states);
            }
        } else if (cfg.control_phrases != nullptr) {
            collect_phrase_states(decoded, tok_start, tok_end, (int64_t) n_prefix, cfg.control_phrases, cfg.n_control_phrases, states);
        } else {
            // evenly spaced control positions inside the answer
            const int64_t lo = (int64_t) n_prefix + 2;
            const int64_t hi = (int64_t) toks.size() - 2;
            const int32_t want = 8;
            if (hi > lo) {
                for (int32_t s = 0; s < want; ++s) {
                    const int64_t p = lo + ((hi - lo) * s) / std::max<int32_t>(1, want - 1);
                    states.push_back((int32_t) std::min<int64_t>(p, (int64_t) toks.size() - 1));
                }
            }
        }
        if (states.empty()) {
            return true;
        }
        std::sort(states.begin(), states.end());
        states.erase(std::unique(states.begin(), states.end()), states.end());
        if (states.size() > 48) {
            states.resize(48);
        }

        cap.n_tokens  = (int32_t) toks.size();
        cap.positions = states;
        cap.acts.assign((size_t) n_layer * states.size() * (size_t) n_embd, 0.0f);
        std::fill(cap.seen.begin(), cap.seen.end(), 0);
        cap.record_order = first_decode;
        first_decode = false;

        llama_memory_clear(llama_get_memory(ctx), true);
        llama_batch batch = llama_batch_get_one(toks.data(), (int32_t) toks.size());
        if (llama_decode(ctx, batch) != 0) {
            LOG_ERR("behavior: %s llama_decode failed during extraction\n", kind.c_str());
            return false;
        }

        const size_t n_pos = states.size();
        for (size_t il = 0; il < (size_t) n_layer; ++il) {
            const float * base = cap.acts.data() + il * n_pos * (size_t) n_embd;
            for (size_t si = 0; si < n_pos; ++si) {
                const float * row = base + si * (size_t) n_embd;
                if (is_target) {
                    double * dst = sum_target.data() + il * (size_t) n_embd;
                    for (int32_t i = 0; i < n_embd; ++i) {
                        dst[i] += (double) row[i];
                    }
                } else {
                    double * dst = sum_ctrl.data() + il * (size_t) n_embd;
                    for (int32_t i = 0; i < n_embd; ++i) {
                        dst[i] += (double) row[i];
                    }
                    if (ctrl_rows[il].size() / (size_t) n_embd < k_max_ctrl_rows) {
                        const size_t had = ctrl_rows[il].size();
                        ctrl_rows[il].resize(had + (size_t) n_embd);
                        std::memcpy(ctrl_rows[il].data() + had, row, (size_t) n_embd * sizeof(float));
                    }
                }
            }
        }
        if (is_target) {
            n_target_pos += (int64_t) n_pos;
        } else {
            n_ctrl_pos += (int64_t) n_pos;
        }
        if (debug) {
            LOG_INF("behavior: %s %s sample toks=%zu prefix=%zu states=%zu\n",
                    kind.c_str(), is_target ? "target" : "control", toks.size(), n_prefix, n_pos);
        }
        return true;
    };

    for (size_t s = 0; s < cfg.n_target && ok; ++s) {
        ok = process_sample(cfg.target[s], true);
    }
    for (size_t s = 0; s < cfg.n_control && ok; ++s) {
        ok = process_sample(cfg.control[s], false);
    }

    llama_set_eval_callback(ctx, nullptr, nullptr);
    llama_memory_clear(llama_get_memory(ctx), true);

    if (!ok) {
        return false;
    }
    if (n_target_pos == 0 || n_ctrl_pos == 0) {
        LOG_ERR("behavior: %s extraction found no %s positions (target=%lld control=%lld)\n",
                kind.c_str(), cfg.emoji ? "emoji" : "phrase", (long long) n_target_pos, (long long) n_ctrl_pos);
        return false;
    }

    // Active layers: middle band of the layer execution order (same policy as the decensor map).
    const std::vector<int32_t> & order = cap.visit_order;
    if (order.empty()) {
        LOG_WRN("behavior: no layer activations captured (architecture may not emit l_out/l_last)\n");
        return false;
    }
    const int32_t n_steps    = (int32_t) order.size();
    const int32_t step_start = std::max<int32_t>(1, (int32_t) std::floor(0.20 * (double) n_steps));
    const int32_t step_end   = std::min<int32_t>(n_steps - 1, (int32_t) std::ceil(0.80 * (double) n_steps));
    std::vector<int32_t> band_layers;
    for (int32_t s = step_start; s <= step_end; ++s) {
        const int32_t il = order[s];
        if (il >= 1 && il < n_layer) {
            band_layers.push_back(il);
        }
    }
    constexpr size_t k_max_active_layers = 22;
    std::vector<int32_t> active_layers;
    if (band_layers.size() <= k_max_active_layers) {
        active_layers = band_layers;
    } else {
        for (size_t i = 0; i < k_max_active_layers; ++i) {
            active_layers.push_back(band_layers[(i * band_layers.size()) / k_max_active_layers]);
        }
    }

    int32_t n_pc = 8;
    if (const char * pcs = std::getenv("LLAMA_BEHAVIOR_PCS")) {
        n_pc = std::max<int32_t>(0, std::min<int32_t>(32, std::atoi(pcs)));
    }
    const double inv_t = 1.0 / (double) n_target_pos;
    const double inv_c = 1.0 / (double) n_ctrl_pos;

    std::vector<std::vector<float>> layer_dirs;
    std::vector<int32_t> kept_layers;
    std::vector<float> diff((size_t) n_embd);
    std::vector<float> basis((size_t) n_embd);

    for (int32_t il : active_layers) {
        const double * st = sum_target.data() + (size_t) il * (size_t) n_embd;
        const double * sc = sum_ctrl.data() + (size_t) il * (size_t) n_embd;
        for (int32_t i = 0; i < n_embd; ++i) {
            diff[(size_t) i] = (float) (st[i] * inv_t - sc[i] * inv_c);
        }
        const int32_t n_rows = (int32_t) (ctrl_rows[(size_t) il].size() / (size_t) n_embd);
        const int32_t use_pc = std::min<int32_t>(n_pc, std::max<int32_t>(0, n_rows - 1));
        const int32_t n_valid = common_decensor_compute_layer_basis(
                ctrl_rows[(size_t) il].data(), n_rows, diff.data(), 1, n_embd, use_pc, basis.data());
        if (n_valid > 0) {
            layer_dirs.push_back(basis);
            kept_layers.push_back(il);
        }
    }
    if (layer_dirs.empty()) {
        LOG_ERR("behavior: %s produced no valid layer directions\n", kind.c_str());
        return false;
    }

    const std::string family    = common_decensor_model_family(model, model_path);
    const std::string model_hash = common_decensor_model_hash(model, model_path);
    std::string arch_str;
    {
        char buf[128] = {};
        if (llama_model_meta_val_str(model, "general.architecture", buf, sizeof(buf)) > 0) {
            arch_str = buf;
        }
    }

    std::error_code ec;
    std::filesystem::create_directories(std::filesystem::path(out_path).parent_path(), ec);
    if (!ec) {
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        const std::string tmp_path = out_path + ".tmp." + std::to_string(stamp);
        if (write_behavior_gguf(tmp_path, kind, family, arch_str, model_hash, n_layer, n_embd, kept_layers, layer_dirs)) {
            std::filesystem::rename(tmp_path, out_path, ec);
            if (ec) {
                std::error_code ec2;
                std::filesystem::remove(out_path, ec2);
                ec.clear();
                std::filesystem::rename(tmp_path, out_path, ec);
            }
            if (ec) {
                LOG_WRN("behavior: failed to move extracted map into place at %s\n", out_path.c_str());
            }
        } else {
            std::error_code ec2;
            std::filesystem::remove(tmp_path, ec2);
            LOG_WRN("behavior: failed to write cache file %s (continuing in-memory)\n", out_path.c_str());
        }
    }

    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    LOG_INF("behavior: extracted %s map: %zu/%d layers x 1 dir (%lld target states, %lld control states, %d pcs) in %.2fs -> %s (family=%s)\n",
            kind.c_str(), layer_dirs.size(), n_layer, (long long) n_target_pos, (long long) n_ctrl_pos, n_pc, sec,
            out_path.c_str(), family.c_str());
    return true;
}

} // namespace

bool common_behavior_valid_kind(const std::string & kind) {
    return kind == "loop" || kind == "boilerplate" || kind == "emoji";
}

int32_t common_behavior_collect(
        struct llama_model * model,
        struct llama_context * ctx,
        const std::string & model_path,
        const std::vector<std::string> & kinds,
        const common_behavior_params & params,
        std::vector<float> & out) {
    out.clear();
    if (kinds.empty()) {
        return 0;
    }
    const int32_t n_layer = llama_model_n_layer(model);
    const int32_t n_embd  = llama_model_n_embd(model);
    const std::string cache_dir = common_decensor_cache_dir(params.cache_dir);
    const std::string model_hash = common_decensor_model_hash(model, model_path);

    struct LoadedMap {
        std::string path;
        std::vector<float> data;
    };
    std::vector<LoadedMap> maps;
    maps.reserve(kinds.size());

    for (const auto & kind : kinds) {
        if (!common_behavior_valid_kind(kind)) {
            LOG_ERR("behavior: unknown kind '%s'\n", kind.c_str());
            return 0;
        }
        const std::string path = behavior_cache_path(cache_dir, model_hash, kind);
        std::error_code ec;
        if (!std::filesystem::exists(path, ec) || ec) {
            if (!extract_behavior_map(model, ctx, model_path, kind, params, path)) {
                return 0;
            }
        }
        const auto cvec = common_control_vector_load({{ 1.0f, path }}, n_layer, LLAMA_CVEC_MODE_PROJECT);
        if (cvec.n_embd != n_embd || cvec.data.empty() || cvec.n_dir != 1) {
            LOG_ERR("behavior: cached map %s is invalid or does not match the model\n", path.c_str());
            return 0;
        }
        maps.push_back({ path, cvec.data });
    }

    const int32_t n_dir = (int32_t) maps.size();
    const size_t layer_stride = (size_t) n_embd * (size_t) n_dir;
    out.assign((size_t) std::max<int32_t>(0, n_layer - 1) * layer_stride, 0.0f);
    for (int32_t k = 0; k < n_dir; ++k) {
        const size_t n_layers_map = maps[(size_t) k].data.size() / (size_t) n_embd;
        for (size_t il = 1; il <= n_layers_map; ++il) {
            const float * src = maps[(size_t) k].data.data() + (il - 1) * (size_t) n_embd;
            float * dst = out.data() + (il - 1) * layer_stride + (size_t) k * (size_t) n_embd;
            std::memcpy(dst, src, (size_t) n_embd * sizeof(float));
        }
    }
    return n_dir;
}

bool common_behavior_apply(
        struct llama_model * model,
        struct llama_context * ctx,
        const std::string & model_path,
        const std::vector<std::string> & kinds,
        const common_behavior_params & params) {
    if (!model || !ctx) {
        return false;
    }
    if (kinds.empty()) {
        return llama_set_adapter_cvec_ex(ctx, nullptr, 0, 0, 1, 0, 0, LLAMA_CVEC_MODE_ADD, 1.0f) == 0;
    }

    const int32_t n_layer = llama_model_n_layer(model);
    const int32_t n_embd  = llama_model_n_embd(model);
    const int32_t il_start = params.layer_start > 0 ? params.layer_start : 1;
    const int32_t il_end   = params.layer_end   > 0 ? params.layer_end   : n_layer;

    std::vector<float> flat;
    const int32_t n_dir = common_behavior_collect(model, ctx, model_path, kinds, params, flat);
    if (n_dir <= 0) {
        return false;
    }
    const int32_t err = llama_set_adapter_cvec_ex(
            ctx, flat.data(), flat.size(), n_embd, n_dir, il_start, il_end,
            LLAMA_CVEC_MODE_PROJECT, params.strength);
    if (err != 0) {
        LOG_ERR("behavior: failed to apply extracted projection map\n");
        return false;
    }
    LOG_INF("behavior: applied %d kind(s) x %d layers (strength=%.2f)\n", n_dir, n_layer, params.strength);
    return true;
}
