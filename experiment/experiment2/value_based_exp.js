// Value-Based Decision Making Experiment
// Stage 0: Preview, Stage 1: Ratings, Stage 2: 3-Choice + Confidence

// =================================================================
// ⚙️ CONFIGURATION & TEST MODE
// =================================================================
const TEST_MODE = false; // <-- SET TO false FOR THE REAL EXPERIMENT

const NUM_IMAGES = 64; // Total images in the stimulus folder

// --- Stage 1 Settings ---
const STAGE1_ROUNDS = TEST_MODE ? 1 : 3;
const STAGE1_ITEMS_PER_ROUND = TEST_MODE ? 10 : NUM_IMAGES;

// --- Stage 2 Settings ---
const STAGE2_TRIALS = TEST_MODE ? 6 : 600; 
const BLOCK_SIZE = TEST_MODE ? 3 : 30;

let stimuli_data = [];

// =================================================================
// 1. DATA LOADING
// =================================================================
Papa.parse("Stimulus/stimulus_mapping.csv", {
    download: true,
    header: true,
    complete: function(results) {
        stimuli_data = results.data;
        console.log("CSV loaded successfully");
        runExperiment();
    },
    error: function(err) {
        console.warn("Could not load CSV. Running with fallback descriptions.", err);
        for(let i=1; i<=NUM_IMAGES; i++) {
            stimuli_data.push({ new_index: i, item_description: "Food Item " + i });
        }
        runExperiment();
    }
});

// =================================================================
// 2. MAIN EXPERIMENT BUILDER
// =================================================================
function runExperiment() {
    const jsPsych = initJsPsych({ display_element: 'jspsych-target' });
    const timeline = [];

    // Preload Images
    let preload_images = ['card.png'];
    for(let i=1; i<=NUM_IMAGES; i++) preload_images.push(`Stimulus/${i}.jpg`);
    
    timeline.push({ 
        type: jsPsychPreload, 
        images: preload_images,
        show_detailed_errors: true,
        continue_after_error: true 
    });

    // Enter Fullscreen
    timeline.push({ type: jsPsychFullscreen, fullscreen_mode: true });

    // =================================================================
    // 📖 PROFESSIONAL WELCOME & OVERVIEW SCREEN
    // =================================================================
    timeline.push({
        type: jsPsychInstructions,
        pages: [
            `<div class='centerbox'>
                <h2 style='color: #2c3e50; margin-bottom: 25px;'>Welcome to the Experiment</h2>
                <p style='text-align: left; font-size: 18px; line-height: 1.6;'>Thank you for participating in this research study.</p>
                <p style='text-align: left; font-size: 18px; line-height: 1.6;'>This experiment investigates <b>value-based decision making</b>—specifically, how people make choices about food items and evaluate their confidence in those decisions.</p>
                <p style='text-align: left; font-size: 18px; line-height: 1.6;'>Your responses will help us better understand the psychological and cognitive processes underlying everyday preferences and choices.</p>
            </div>`,
            `<div class='centerbox'>
                <h2 style='color: #2c3e50; margin-bottom: 25px;'>Experiment Overview</h2>
                <p style='text-align: left; font-size: 18px;'>This study consists of three main stages:</p>
                <ul style='text-align: left; font-size: 18px; line-height: 1.8;'>
                    <li><b>Stage 1 (Familiarization):</b> You will passively view all the food items available in this study to familiarize yourself with the options.</li>
                    <li><b>Stage 2 (Value Rating):</b> You will see each food item individually and rate how much you would want to eat it using a continuous slider.</li>
                    <li><b>Stage 3 (Decision Task):</b> You will be presented with three food items at a time. You will choose the one you most prefer to eat, and then rate your confidence in that choice.</li>
                </ul>
            </div>`,
            `<div class='centerbox'>
                <h2 style='color: #2c3e50; margin-bottom: 25px;'>Important Instructions</h2>
                <ul style='text-align: left; font-size: 18px; line-height: 1.8;'>
                    <li>Please complete this experiment in a quiet environment free from distractions.</li>
                    <li>There are no "right" or "wrong" answers—we are only interested in your genuine personal preferences.</li>
                    <li>Please use your computer mouse or trackpad to make your selections throughout the task.</li>
                </ul>
                <p style='font-size: 18px; margin-top: 40px;'>When you are ready, click <b>Next</b> to provide some basic background information and begin!</p>
                ${TEST_MODE ? "<p style='color:red; font-weight:bold; text-align:center; margin-top: 20px;'>[SYSTEM NOTICE: TEST MODE IS CURRENTLY ACTIVE]</p>" : ""}
            </div>`
        ],
        show_clickable_nav: true
    });

    // =================================================================
    // 📋 DEMOGRAPHICS & CALIBRATION 
    // =================================================================

    function createDemographicQuestionnaire() {
        return `
            <div style="max-width: 700px; margin: 0 auto; text-align: left; padding: 20px;">
                <h2 style="text-align: center; margin-bottom: 30px;">Participant Information</h2>
                ${TEST_MODE ? "<h3 style='color:red; text-align:center;'>[TEST MODE ACTIVE]</h3>" : ""}
                
                <form id="demographics-form">
                    <div style="background-color: #f8f9fa; padding: 30px; border-radius: 8px;">
                        <div style="margin-bottom: 25px;">
                            <label style="display: block; margin-bottom: 8px; font-weight: bold; font-size: 16px;">Age: *</label>
                            <input type="number" id="p_age" required min="10" max="100" style="width: 100%; padding: 10px; font-size: 16px; border: 2px solid #ddd; border-radius: 4px;" ${TEST_MODE ? 'value="25"' : ''}>
                        </div>
                        <div style="margin-bottom: 25px;">
                            <label style="display: block; margin-bottom: 8px; font-weight: bold; font-size: 16px;">Gender: *</label>
                            <select id="p_gender" required style="width: 100%; padding: 10px; font-size: 16px; border: 2px solid #ddd; border-radius: 4px;">
                                <option value="" ${!TEST_MODE ? 'selected' : ''}>-- Please Select --</option>
                                <option value="Male">Male</option><option value="Female">Female</option><option value="Other" ${TEST_MODE ? 'selected' : ''}>Other</option><option value="Prefer not to say">Prefer not to say</option>
                            </select>
                        </div>
                        <div style="margin-bottom: 25px;">
                            <label for="p_handedness" style="display: block; margin-bottom: 8px; font-weight: bold; font-size: 16px;">Handedness: *</label>
                            <select id="p_handedness" required style="width: 100%; padding: 10px; font-size: 16px; border: 2px solid #ddd; border-radius: 4px;">
                                <option value="" ${!TEST_MODE ? 'selected' : ''}>-- Please Select --</option>
                                <option value="Right" ${TEST_MODE ? 'selected' : ''}>Right</option>
                                <option value="Left">Left</option>
                                <option value="Ambidextrous">Ambidextrous</option>
                            </select>
                        </div>
                        <div style="margin-bottom: 25px;">
                            <label for="p_vision" style="display: block; margin-bottom: 8px; font-weight: bold; font-size: 16px;">Vision: *</label>
                            <select id="p_vision" required style="width: 100%; padding: 10px; font-size: 16px; border: 2px solid #ddd; border-radius: 4px;">
                                <option value="" ${!TEST_MODE ? 'selected' : ''}>-- Please Select --</option>
                                <option value="Normal" ${TEST_MODE ? 'selected' : ''}>Normal</option>
                                <option value="Corrected to normal">Corrected to normal</option>
                                <option value="Other">Other</option>
                            </select>
                        </div>
                        
                        <div style="text-align: center; margin-top: 40px;">
                            <button type="submit" class="jspsych-btn" style="font-size: 18px; padding: 12px 40px;">Continue</button>
                        </div>
                    </div>
                </form>
            </div>
        `;
    }

    // We now use KeyboardResponse with NO_KEYS so jsPsych doesn't auto-advance on button clicks
    timeline.push({
        type: jsPsychHtmlKeyboardResponse,
        stimulus: createDemographicQuestionnaire(),
        choices: "NO_KEYS",
        on_load: function() {
            // This event only fires if the browser confirms ALL required fields are filled
            document.getElementById('demographics-form').addEventListener('submit', function(e) {
                e.preventDefault(); // Prevents the page from refreshing/reloading

                // 100% guarantee data is saved safely to global jsPsych data before moving on
                jsPsych.data.addProperties({
                    participant_age: document.getElementById('p_age').value,
                    participant_gender: document.getElementById('p_gender').value,
                    participant_handedness: document.getElementById('p_handedness').value,
                    participant_vision: document.getElementById('p_vision').value
                });

                // Manually advance to the next screen only after everything is safely locked in
                jsPsych.finishTrial();
            });
        }
    });

    // (The jsPsychVirtualChinrest code immediately follows this below...)

    timeline.push({
        type: jsPsychVirtualChinrest, 
        blindspot_reps: TEST_MODE ? 1 : 3, 
        resize_units: "px", pixels_per_unit: 1,
        item_path: "card.png", 
        viewing_distance_report: 'none',
        on_finish: data => { 
            jsPsych.data.addProperties({ 
                pixels_per_mm: data.px2mm, 
                viewing_distance_mm: data.view_dist_mm 
            }); 
        }
    });

    // =================================================================
    // ⭐ STAGE 0: PREVIEW
    // =================================================================
    timeline.push({
        type: jsPsychInstructions,
        pages: [
            `<div class='centerbox'>
                <h2>Stage 1: Familiarization</h2>
                <p>In this first part, you will view all the food items available in this experiment.</p>
                <p>Each item will appear on the screen automatically. Please pay close attention to familiarize yourself with the full range of options.</p>
                <p>You can press any key to skip through the images quickly.</p>
                ${TEST_MODE ? "<p style='color:red;'><b>TEST MODE:</b> You can press any key to skip through the images quickly.</p>" : ""}
            </div>`
        ],
        show_clickable_nav: true
    });

    let stage0_vars = [];
    for (let i = 1; i <= NUM_IMAGES; i++) {
        let row = stimuli_data.find(r => parseInt(r.new_index) === i);
        stage0_vars.push({ idx: i, desc: row ? row.item_description : "Food item " + i });
    }

    timeline.push({
        timeline: [{
            type: jsPsychHtmlKeyboardResponse,
            stimulus: function() {
                return `
                    <div class='centerbox' style='box-shadow: none; display: flex; flex-direction: column; justify-content: center; align-items: center; min-height: 400px;'>
                        <img src='Stimulus/${jsPsych.timelineVariable('idx')}.jpg' style='max-height: 350px; border-radius: 8px; box-shadow: 0 4px 15px rgba(0,0,0,0.1);'/>
                    </div>`;
            },
            choices: TEST_MODE ? "ALL_KEYS" : "ALL_KEYS", trial_duration: 1800, 
            data: { 
                phase: 'stage0_preview', 
                image_index: jsPsych.timelineVariable('idx'),
                item_description: jsPsych.timelineVariable('desc') 
            }
        }],
        timeline_variables: stage0_vars
    });

    // =================================================================
    // 📊 STAGE 1: RATINGS
    // =================================================================
    timeline.push({
        type: jsPsychInstructions,
        pages: [
            `<div class='centerbox'>
                <h2>Stage 2: Value Rating</h2>
                <p>Now, you will be shown food items one by one.</p>
                <p>Your task is to rate <b>how much you would want to eat this food item</b>.</p>
                <p><b>Drag the slider to indicate your preference, then click Continue.</b> The slider does not display numbers, just rely on your feeling.</p>
                <br>
                <div style='background-color: #fff3cd; border-left: 5px solid #ffc107; padding: 15px; margin-top: 15px; border-radius: 4px; text-align: left;'>
                    <p style='margin: 0; color: #856404; font-size: 16px; font-weight: bold;'>Important Note:</p>
                    <p style='margin-top: 5px; color: #856404; font-size: 16px;'>Please only use the ends of the scale for your most and least favorite items. Not more than 1 or 2 items should be rated as the most extreme.</p>
                </div>
                ${TEST_MODE ? "<p style='color:red; margin-top: 20px;'><b>TEST MODE:</b> You will only rate " + STAGE1_ITEMS_PER_ROUND + " items.</p>" : ""}
            </div>`
        ],
        show_clickable_nav: true
    });

    for (let round = 1; round <= STAGE1_ROUNDS; round++) {
        if (round > 1) {
            timeline.push({ 
                type: jsPsychHtmlButtonResponse, 
                stimulus: `<div class='centerbox'>
                    <h2>Round ${round} of ${STAGE1_ROUNDS}</h2>
                    <p>Take a short break if needed.</p>
                    <div style="background: #eaf2f8; padding: 15px; border-radius: 5px; text-align: left; margin-top: 20px;">
                        <p style="margin: 0; color: #2980b9; font-size: 16px;"><b>Note:</b> You will now see some of the same items again. If that happens, please try to give an independent rating based on your <b>current desire</b> to eat the item instead of trying to remember what you answered in the previous round.</p>
                    </div>
                </div>`, 
                choices: ['Continue'] 
            });
        }

        let round_items = jsPsych.randomization.sampleWithoutReplacement(Array.from({length: NUM_IMAGES}, (_, i) => i + 1), STAGE1_ITEMS_PER_ROUND);
        timeline.push({
            timeline: [{
                type: jsPsychHtmlSliderResponse,
                stimulus: function() {
                    return `<div class='centerbox' style='box-shadow: none; background: transparent; padding-bottom: 10px;'>
                                <img src='Stimulus/${jsPsych.timelineVariable('idx')}.jpg' style='max-height: 250px; border-radius: 8px; filter: drop-shadow(0 4px 6px rgba(0,0,0,0.1));' />
                            </div>`;
                },
                prompt: `<h3 style='margin-bottom: 25px;'>How much would you want to eat this food item?</h3>`,
                labels: ['<span style="font-size: 16px; font-weight: bold;">Not at all</span>', '<span style="font-size: 16px; font-weight: bold;">Very much</span>'],
                slider_width: 600, require_movement: true, slider_start: function() { return Math.floor(Math.random() * 21) + 40; },
                data: function() { return { phase: 'stage1_rating', round: round, image_index: jsPsych.timelineVariable('idx') }; }
            }],
            timeline_variables: round_items.map(i => ({ idx: i }))
        });
    }

    // =================================================================
    // 🎯 STAGE 2: MATHEMATICAL TRIAL PRE-GENERATION
    // =================================================================
    let generated_triplets = [];
    let valid_design = false;
    let all_ids = Array.from({length: NUM_IMAGES}, (_, i) => i + 1);

    while (!valid_design) {
        generated_triplets = [];
        let counts = Array(NUM_IMAGES + 1).fill(0);
        
        for (let t = 0; t < STAGE2_TRIALS; t++) {
            let triplet = jsPsych.randomization.sampleWithoutReplacement(all_ids, 3);
            generated_triplets.push(triplet);
            counts[triplet[0]]++; counts[triplet[1]]++; counts[triplet[2]]++;
        }
        
        let min_count = Math.min(...counts.slice(1)); 
        if (min_count >= 10 || TEST_MODE) {
            valid_design = true;
            console.log("Stage 2 strictly generated. The rarest image appeared " + min_count + " times.");
        }
    }

    // =================================================================
    // 🎯 STAGE 3: 3-CHOICE & CONFIDENCE
    // =================================================================
    timeline.push({
        type: jsPsychInstructions,
        pages: [
            `<div class='centerbox'>
                <h2>Stage 3: Decision Task</h2>
                <p>In this final section, you will see <b>three food items</b> side-by-side.</p>
                <p>Please select the one item you <b>most prefer to eat</b> by clicking on its image.</p>
                <p>After each choice, we will ask you to rate your confidence. Specifically, you will rate how confident you are that you'll make the same choice if given these 3 items again.</p>
                <p>Please rate this on a <b>4-point scale</b> (1 = Lowest Confidence, 4 = Highest Confidence).</p>
                ${TEST_MODE ? "<p style='color:red;'><b>TEST MODE:</b> Showing " + STAGE2_TRIALS + " total trials.</p>" : ""}
            </div>`
        ],
        show_clickable_nav: true
    });

    for (let t = 0; t < STAGE2_TRIALS; t++) {
        
        // Break screen with added reminder
        if (t > 0 && t % BLOCK_SIZE === 0) {
            timeline.push({ 
                type: jsPsychHtmlButtonResponse, 
                stimulus: `
                <div class='centerbox'>
                    <h2>Break Time</h2>
                    <p>You have completed ${t} out of ${STAGE2_TRIALS} decisions.</p>
                    <p style="color: #c0392b; font-size: 18px; font-weight: bold; margin: 25px 0;">Remember to carefully consider each choice and rate your confidence accordingly.</p>
                    <p>Take a short rest, then click Continue when you are ready.</p>
                </div>`, 
                choices: ['Continue'] 
            });
        }

        let triplet = generated_triplets[t];

        // 1. Visual Fixation
        timeline.push({
            type: jsPsychHtmlKeyboardResponse,
            stimulus: `<div style="font-size: 60px; font-weight: bold; color: #333;">+</div>`,
            choices: "NO_KEYS",
            trial_duration: 800,
            data: { phase: 'stage2_fixation', trial_num: t+1 }
        });

        // 2. Choice Trial (triangle layout: top, bottom-left, bottom-right)
        timeline.push({
            type: jsPsychHtmlButtonResponse,
            stimulus: `
                <style>
                    #jspsych-html-button-response-btngroup {
                        display: grid !important;
                        grid-template-columns: 1fr 1fr;
                        grid-template-rows: auto auto;
                        column-gap: 80px;
                        row-gap: 40px;
                        justify-items: center;
                        align-items: center;
                        max-width: 700px;
                        margin: 0 auto;
                    }
                    #jspsych-html-button-response-btngroup > div:nth-child(1) {
                        grid-column: 1 / span 2;
                        grid-row: 1;
                    }
                    #jspsych-html-button-response-btngroup > div:nth-child(2) {
                        grid-column: 1;
                        grid-row: 2;
                    }
                    #jspsych-html-button-response-btngroup > div:nth-child(3) {
                        grid-column: 2;
                        grid-row: 2;
                    }
                </style>
                <div style='margin-bottom: 40px;'><h2 style='color:#333; font-size:28px;'>Which food item do you prefer to eat?</h2></div>`,
            choices: [ `Stimulus/${triplet[0]}.jpg`, `Stimulus/${triplet[1]}.jpg`, `Stimulus/${triplet[2]}.jpg` ],
            button_html: '<button class="choice-btn"><img src="%choice%" class="choice-img"></button>',
            data: {
                phase: 'stage2_choice', trial_num: t+1,
                item_top: triplet[0], item_bottom_left: triplet[1], item_bottom_right: triplet[2]
            },
            on_finish: function(data) {
                const positions = ['top', 'bottom_left', 'bottom_right'];
                data.chosen_position = positions[data.response];
                data.chosen_item = triplet[data.response];
            }
        });

        // 3. Updated Psychology Confidence Rating
        timeline.push({
            type: jsPsychHtmlButtonResponse,
            stimulus: function () {
                const last_choice_data = jsPsych.data.get().last(1).values()[0];
                return `
                <div class='centerbox' style='box-shadow: none; width: 850px;'>
                    <p style="font-size:18px;">You selected:</p>
                    <img src="Stimulus/${last_choice_data.chosen_item}.jpg" style="max-height: 180px; border: 4px solid #3498db; border-radius: 8px; margin-bottom: 25px;">
                    <p style="font-size:24px; font-weight:bold; margin-bottom: 30px;">How confident are you that you'll make the same choice if given these 3 items again?</p>
                </div>`;
            },
            choices: [
                '1<div class="conf-label">Lowest<br>Confidence</div>', 
                '2', 
                '3', 
                '4<div class="conf-label">Highest<br>Confidence</div>'
            ],
            button_html: '<button class="jspsych-btn confidence-btn">%choice%</button>',
            data: { phase: 'stage2_confidence', trial_num: t+1 },
            on_finish: function(data) {
                data.confidence = parseInt(data.response) + 1;
            }
        });
    }

    // =================================================================
    // 💾 DATA SAVING & ENDING
    // =================================================================
    timeline.push({ 
        type: jsPsychHtmlKeyboardResponse, 
        stimulus: "<div class='centerbox'><h2>Saving Data...</h2><p>Please wait a moment.</p></div>", 
        choices: "NO_KEYS", trial_duration: 1500, 
        on_load: function() { 
            const csvData = jsPsych.data.get().csv(); 
            fetch("save_data.php", { 
                method: "POST", headers: { "Content-Type": "application/x-www-form-urlencoded" }, 
                body: "filename=valuebased_exp_" + Date.now() + ".csv&csvdata=" + encodeURIComponent(csvData) 
            }).catch(e => console.log("Save request failed:", e)); 
        } 
    });

    timeline.push({ type: jsPsychHtmlKeyboardResponse, stimulus: "<div class='centerbox'><h2>Finished!</h2><p>Thank you for participating. You may now close this window. Your credit will be sent within 24 hours, please send an email to bsong91@gatech.edu if you didn't receive it.</p></div>", choices: "NO_KEYS" });

    jsPsych.run(timeline);
}