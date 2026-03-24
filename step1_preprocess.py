import mne
import numpy as np
import warnings
warnings.filterwarnings('ignore')
mne.set_log_level('WARNING')

print("Step 1: Processing Brain Signals for Wheelchair Control...")
raw = mne.io.read_raw_gdf("BCICIV/A01T.gdf", preload=True)

# 8-30 Hz bandpass filter (Motor Imagery frequencies)
raw.filter(l_freq=8.0, h_freq=30.0, method='iir')

events, event_dict = mne.events_from_annotations(raw)

left_event_id = None
right_event_id = None
for key, val in event_dict.items():
    if key == '769': left_event_id = val # Left Hand
    elif key == '770': right_event_id = val # Right Hand

if left_event_id is None: left_event_id = 7
if right_event_id is None: right_event_id = 8

tmin, tmax = 0.5, 2.5
picks = mne.pick_types(raw.info, meg=False, eeg=True, eog=False)

epochs = mne.Epochs(raw, events, event_id={'Left': left_event_id, 'Right': right_event_id}, 
                    tmin=tmin, tmax=tmax, picks=picks, baseline=None, preload=True)

X = epochs.get_data()
y_mne = epochs.events[:, -1]

y = np.zeros(len(y_mne))
y[y_mne == right_event_id] = 1 # 0 = Left, 1 = Right

X = X[:, :, :500]

print(f"Extraction Complete -> Shape: {X.shape}")
np.savez('wheelchair_eeg.npz', signals=X, labels=y)
print("Data saved as 'wheelchair_eeg.npz'")
